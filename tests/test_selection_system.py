"""选样系统的端到端与单元测试。

覆盖交换约定中的关键口径：分块幂等与权威次序、稳定精度、类代表替代、
互斥与席位、预览/确认版本协议、外部占用不撤回已预留、抽样确定性与
64 位概率、紧凑求解器正确性、规模流水线的受限内存与不展开笛卡尔积。
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

from diffraction.audit import AuditJournal
from diffraction.compact import CompactMatchingSolver, reach_bits_from_catalog
from diffraction.engine import SelectionEngine
from diffraction.feasibility import (
    BacktrackingSolver,
    FeasibilityContext,
    FlowSolver,
    is_completable,
)
from diffraction.ingest import (
    CandidateCatalog,
    ChunkAssembler,
    ChunkConflict,
    ScoreView,
    build_scale_candidate,
    slot_version,
)
from diffraction.ranking import greedy_topk
from diffraction.sampling import explore_sample, softmax64
from diffraction.types import (
    Candidate,
    PlanState,
    RoundSpec,
    Selection,
)
from diffraction.workspace import Workspace, WorkspaceLimit
from diffraction.pipeline import ScalePipeline

SAMPLES = ROOT / "samples"


def load_data():
    return json.loads((SAMPLES / "request.json").read_text(encoding="utf-8"))


def make_rows(data):
    return [tuple(row[:5]) + (i,) for i, row in enumerate(data["candidates"])]


def make_spec(data):
    season = data["season"]
    return RoundSpec(
        slots=tuple(season["slots"]),
        category_min=dict(season["category_min"]),
        pick=season["pick"],
        temperature=season["temperature"],
        seed=season["seed"],
        mutual_exclusion=[frozenset(p) for p in season["mutual_exclusion"]],
        batches=tuple(data["chunks"].keys()),
    )


def chunk_rows(data, bid):
    return [
        tuple(data["candidates"][i][:5]) + (i,)
        for i in data["chunks"][bid]
    ]


def build_engine(data, scores=None):
    if scores is None:
        scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)
    return SelectionEngine(make_spec(data), scores, journal=AuditJournal())


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.data = load_data()

    def test_chunk_idempotent_and_order_independent(self):
        a = ChunkAssembler(self.data["chunks"].keys())
        b = ChunkAssembler(self.data["chunks"].keys())
        for bid in self.data["chunks"]:
            a.add_chunk(bid, chunk_rows(self.data, bid))
        # 逆序到达：每个批次第一次出现是新内容，第二轮全部为重复传输。
        order = list(self.data["chunks"].keys())[::-1]
        for bid in order:
            self.assertTrue(b.add_chunk(bid, chunk_rows(self.data, bid)))
        for bid in self.data["chunks"]:
            self.assertFalse(b.add_chunk(bid, chunk_rows(self.data, bid)))
        self.assertEqual(a.ordered_rows(), b.ordered_rows())
        self.assertEqual(a.candidate_version(), b.candidate_version())
        self.assertEqual([r[0] for r in a.ordered_rows()],
                         [c[0] for c in self.data["candidates"]])

    def test_content_conflict_requires_revision(self):
        asm = ChunkAssembler(self.data["chunks"].keys())
        bid = next(iter(self.data["chunks"]))
        asm.add_chunk(bid, chunk_rows(self.data, bid))
        altered = [list(r) for r in chunk_rows(self.data, bid)]
        altered[0][2] = "film"
        with self.assertRaises(ChunkConflict):
            asm.add_chunk(bid, [tuple(r) for r in altered])
        # 旧内容仍然有效。
        self.assertTrue(asm.complete is False)
        self.assertTrue(asm.add_chunk(bid, [tuple(r) for r in altered], revised=True))

    def test_invalid_rows_and_nan_scores_excluded(self):
        scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)
        asm = ChunkAssembler(self.data["chunks"].keys())
        for bid in self.data["chunks"]:
            asm.add_chunk(bid, chunk_rows(self.data, bid))
        catalog = CandidateCatalog(asm.ordered_rows(), ScoreView(scores))
        ids = {c.cid for c in catalog.eligible()}
        self.assertNotIn("j", ids)  # valid=False
        self.assertNotIn("k", ids)  # valid=False 且分数 NaN
        # l 有效，虽与 d 同类同槽，仍保留在权威候选表内。
        self.assertIn("l", {c.cid for c in catalog.ordered})
        self.assertIn("l", ids)

    def test_fp16_promoted_exactly_to_fp64(self):
        raw = np.array([1.5, 2.25], dtype=np.float16)
        view = ScoreView(raw)
        self.assertEqual(view.score64(0), np.float64(1.5))
        self.assertIsInstance(view.score64(1), np.float64)


class RankingAndFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.data = load_data()
        self.scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)
        self.engine = build_engine(self.data, self.scores)
        for bid in self.data["chunks"]:
            self.engine.receive_chunk(bid, chunk_rows(self.data, bid))

    def _ctx(self):
        return self.engine._context()

    def test_topk_uses_stable_score_then_id_order(self):
        ctx = self._ctx()
        catalog = self.engine._catalog_locked()
        picks, _ = greedy_topk(ctx, catalog, 4)
        # 无外部占用时：a(9) d(7) b(7,同分ID升序b在d后但槽位约束) ...
        self.assertEqual([p.cid for p in picks][:2], ["a", "d"])
        slots = [p.slot for p in picks]
        self.assertEqual(len(slots), len(set(slots)))
        classes = [p.cls for p in picks]
        self.assertEqual(len(classes), len(set(classes)))

    def test_category_minimums_and_distinct_slots(self):
        self.engine.external_reserve("t3")
        res = self.engine.preview("p")
        cats = {s.category for s in res.selections}
        self.assertEqual(cats, {"crystal", "powder", "film"})
        self.assertEqual(len({s.slot for s in res.selections}), 4)

    def test_mutex_never_both_present(self):
        self.engine.external_reserve("t3")
        res = self.engine.preview("p")
        cls = {s.cls for s in res.selections}
        self.assertFalse({"g3", "g5"} <= cls)

    def test_blocked_leader_alternative_is_reported(self):
        self.engine.external_reserve("t3")
        res = self.engine.preview("p")
        g0 = next(b for b in res.blocked_leaders if b["class"] == "g0")
        # a 只支持 t2，仍可入槽；构造一个领导者完全阻塞的类 g2（d/l 只在 t3）。
        g2 = next(b for b in res.blocked_leaders if b["class"] == "g2")
        self.assertEqual(g2["leader"], "d")
        self.assertIsNone(g2["alternative"])
        self.assertIn("g0", res.class_representatives)

    def test_infeasible_when_slots_starve(self):
        for s in ("t1", "t2", "t4", "t5"):
            self.engine.external_reserve(s)
        res = self.engine.preview("starved")
        self.assertEqual(res.state, PlanState.INFEASIBLE)
        self.assertTrue(res.conflicts)

    def test_backtrack_and_flow_agree_on_small_case(self):
        # 去掉互斥后，回溯与流两条参考路径结论一致。
        data = self.data
        spec = RoundSpec(
            slots=tuple(data["season"]["slots"]),
            category_min=dict(data["season"]["category_min"]),
            pick=4, temperature=0.7, seed=1, mutual_exclusion=(),
            batches=tuple(data["chunks"].keys()),
        )
        eng = SelectionEngine(spec, self.scores, journal=AuditJournal())
        for bid in data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(data, bid))
        ctx = eng._context()
        pool = eng._catalog_locked().eligible()
        bt = BacktrackingSolver(ctx).solve(pool) is not None
        flow = FlowSolver(ctx).feasible
        compact = is_completable(ctx, pool)
        self.assertTrue(bt)
        self.assertEqual(bt, flow)
        self.assertEqual(bt, compact)


class PreviewConfirmProtocolTests(unittest.TestCase):
    def setUp(self):
        self.data = load_data()
        self.scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)

    def _fresh(self):
        eng = build_engine(self.data, self.scores)
        return eng

    def test_incomplete_preview_cannot_confirm(self):
        eng = self._fresh()
        eng.receive_chunk("A", chunk_rows(self.data, "A"))
        preview = eng.preview("incomplete")
        self.assertEqual(preview.state, PlanState.INCOMPLETE)
        self.assertEqual(set(preview.missing_batches), {"B", "C"})
        # 用同一个未齐前缀生成的预览，确认时必须拒绝预留。
        eng.receive_chunk("C", chunk_rows(self.data, "C"))
        again = eng.preview("incomplete-2")
        self.assertEqual(again.state, PlanState.INCOMPLETE)
        confirmed = eng.confirm("incomplete-2")
        self.assertEqual(confirmed.state, PlanState.INCOMPLETE)
        self.assertEqual(eng.reserved, [])

    def test_external_occupation_invalidates_preview_but_keeps_reservations(self):
        eng = self._fresh()
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        p1 = eng.preview("p1")
        self.assertEqual(p1.state, PlanState.OK)
        # 另一操作员占走 t3，p1 中 d 绑定 t3。
        conflict = eng.external_reserve("t3")
        self.assertIn("t3", conflict.slots)
        denied = eng.confirm("p1")
        self.assertEqual(denied.state, PlanState.INFEASIBLE)
        self.assertTrue(any("t3" in c.slots for c in denied.conflicts))
        # 剩余容量只列仍空闲的槽；被占的 t3 不再出现，其余槽给出兼容候选。
        self.assertNotIn("t3", denied.remaining_capacity)
        self.assertTrue(denied.remaining_capacity)
        self.assertTrue(any(denied.remaining_capacity.values()))
        # 同版本新预览可以重新选择并成功确认，已确认预留为空（p1 未兑现）。
        p2 = eng.preview("p2")
        confirmed = eng.confirm("p2")
        self.assertEqual(confirmed.state, PlanState.OK)
        self.assertEqual(len(eng.reserved), 4)

    def test_confirmed_reservations_are_not_withdrawn(self):
        eng = self._fresh()
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        eng.confirm("first")
        first = list(eng.reserved)
        # 再次外部占用一个未使用槽，已预留集合保持不变。
        free_slot = next(
            s for s in self.data["season"]["slots"]
            if s not in {x.slot for x in first}
        )
        eng.external_reserve(free_slot)
        self.assertEqual([s.cid for s in eng.reserved], [s.cid for s in first])

    def test_unknown_preview_confirm_rejected(self):
        eng = self._fresh()
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        out = eng.confirm("never-existed")
        self.assertEqual(out.state, PlanState.INFEASIBLE)

    def test_slot_version_changes_on_external_occupation(self):
        eng = self._fresh()
        v0 = eng.current_slot_version()
        eng.external_reserve("t1")
        self.assertNotEqual(v0, eng.current_slot_version())
        self.assertEqual(eng.current_slot_version(),
                         slot_version(s for s in eng.spec.slots if s not in eng.external))


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.data = load_data()
        self.scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)

    def test_deterministic_same_sequence_independent_of_chunk_order(self):
        def run(order):
            eng = build_engine(self.data, self.scores)
            for bid in order:
                eng.receive_chunk(bid, chunk_rows(self.data, bid))
            ctx = eng._context()
            catalog = eng._catalog_locked()
            sels, trace = explore_sample(
                ctx, catalog, 3, self.data["season"]["temperature"],
                self.data["season"]["seed"],
            )
            return [(s.cid, s.slot) for s in sels], [t.uniform for t in trace]

        a, ua = run(list(self.data["chunks"]))
        b, ub = run(list(self.data["chunks"])[::-1])
        self.assertEqual(a, b)
        self.assertEqual(ua, ub)

    def test_softmax64_matches_reference_within_tolerance(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=50).astype(np.float16)
        temp = 0.7
        got = softmax64(x, temp)
        ref_x = np.asarray(x, dtype=np.float64) / temp
        ref_x -= ref_x.max()
        ref = np.exp(ref_x) / np.exp(ref_x).sum()
        self.assertLessEqual(np.max(np.abs(got - ref)), 1e-10)
        self.assertAlmostEqual(float(got.sum()), 1.0, places=12)

    def test_cumulative_intervals_are_left_closed_right_open(self):
        eng = build_engine(self.data, self.scores)
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        ctx = eng._context()
        catalog = eng._catalog_locked()
        _, trace = explore_sample(ctx, catalog, 2, 0.7, 591)
        step = trace[0]
        # ID 升序。
        self.assertEqual(list(step.support), sorted(step.support, key=lambda c: catalog.get(c).key()))
        for u, (cid, left, right) in zip([step.uniform], step.cumulative):
            self.assertLessEqual(left, u)
            self.assertLess(u, right)
            self.assertEqual(cid, step.cid)

    def test_sampling_without_replacement(self):
        eng = build_engine(self.data, self.scores)
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        ctx = eng._context()
        catalog = eng._catalog_locked()
        sels, _ = explore_sample(ctx, catalog, 4, 0.7, 591)
        self.assertEqual(len({s.cid for s in sels}), len(sels))
        self.assertEqual(len({s.cls for s in sels}), len(sels))
        self.assertEqual(len({s.slot for s in sels}), len(sels))

    def test_invalid_temperature_rejected(self):
        with self.assertRaises(ValueError):
            RoundSpec(slots=("t1",), category_min={}, pick=1,
                      temperature=0.0, seed=1, mutual_exclusion=(), batches=())

    def test_confirmed_sampling_writes_auditable_support_trace(self):
        eng = build_engine(self.data, self.scores)
        for bid in self.data["chunks"]:
            eng.receive_chunk(bid, chunk_rows(self.data, bid))
        preview = eng.preview("sample-confirm", mode="sample")
        self.assertEqual(preview.state, PlanState.OK)
        confirmed = eng.confirm("sample-confirm")
        self.assertEqual(confirmed.state, PlanState.OK)
        steps = eng.journal.sampling_support("sample-confirm")
        self.assertEqual(len(steps), len(preview.sampling_trace["steps"]))
        first = steps[0]
        self.assertIn("probabilities", first)
        self.assertIn("cumulative", first)
        self.assertIn("uniform", first)
        self.assertEqual(first["support"], preview.sampling_trace["steps"][0]["support"])


class CompactSolverTests(unittest.TestCase):
    def _catalog_ctx(self, cands, slots, catmin, pick, reserved=(), occupied=frozenset()):
        class _Cat:
            def __init__(self, items):
                self.items = items

            def eligible(self):
                return self.items

            def score(self, c):
                return 1.0

        catalog = _Cat(cands)
        ctx = FeasibilityContext(
            catalog, tuple(slots), dict(catmin), pick, (), tuple(reserved), frozenset(occupied)
        )
        reach, cc = reach_bits_from_catalog(ctx, catalog)
        return ctx, CompactMatchingSolver(ctx, reach, cc)

    def test_deficit_total_guard(self):
        cands = [Candidate("0", "0", "0", frozenset(["t0"]), True, 0)]
        ctx, sol = self._catalog_ctx(cands, ["t0"], {"0": 1, "1": 1}, 1)
        self.assertFalse(sol.feasible)

    def test_force_edge_locks_slot(self):
        cands = [
            Candidate("0", "0", "0", frozenset(["t0", "t1"]), True, 0),
            Candidate("1", "1", "1", frozenset(["t0"]), True, 1),
        ]
        ctx, sol = self._catalog_ctx(cands, ["t0", "t1"], {"0": 1, "1": 1}, 2)
        self.assertTrue(sol.feasible)
        # 强制类 1 占 t0 后，类 0 必须退到 t1，仍可成套。
        self.assertTrue(sol.force_candidate(cands[1], "t0"))
        selectable = sol.selectable_classes()
        self.assertEqual(selectable, {"0", "1"})

    def test_impossible_capacity(self):
        cands = [
            Candidate(str(i), str(i), str(i % 2), frozenset(["t0"]), True, i)
            for i in range(3)
        ]
        ctx, sol = self._catalog_ctx(cands, ["t0"], {"0": 1}, 2)
        self.assertFalse(sol.feasible)


class WorkspaceTests(unittest.TestCase):
    def test_scope_releases_and_budget_enforced(self):
        ws = Workspace(100)
        with ws.scope(40):
            self.assertEqual(ws.used, 40)
            with self.assertRaises(WorkspaceLimit):
                ws.acquire(70, "overflow")
        self.assertEqual(ws.used, 0)

    def test_scale_pipeline_respects_budget_and_never_materializes_cartesian(self):
        data = load_data()
        cfg = data["scale"]
        scores = np.load(SAMPLES / "long_score.npy", mmap_mode="r", allow_pickle=False)
        slot_names = [f"t{i}" for i in range(cfg["slots"])]
        spec = RoundSpec(
            slots=tuple(slot_names), category_min={"0": 2, "1": 2, "2": 2},
            pick=12, temperature=0.7, seed=cfg["seed"],
            mutual_exclusion=(), batches=(),
        )
        ws = Workspace(cfg["budget"])
        pipe = ScalePipeline(
            cfg, spec, scores, ws, block_size=256, frontier_depth=8,
            journal=AuditJournal(),
        )
        result = pipe.run(mode="topk")
        self.assertEqual(result.state, PlanState.OK)
        self.assertEqual(len(result.selections), 12)
        self.assertLessEqual(result.workspace_peak, cfg["budget"])
        # 笛卡尔积若展开为 fp64 将远超预算：32768*32*8 ≈ 8.4MB。
        self.assertGreater(32768 * cfg["slots"] * 8, cfg["budget"])
        # 每类至多一个。
        self.assertEqual(len({s.cls for s in result.selections}), 12)
        cats = [s.category for s in result.selections]
        for cat in ("0", "1", "2"):
            self.assertGreaterEqual(cats.count(cat), 2)

    def test_tiny_budget_reports_workspace_limited_not_wrong_answer(self):
        data = load_data()
        cfg = data["scale"]
        scores = np.load(SAMPLES / "long_score.npy", mmap_mode="r", allow_pickle=False)
        spec = RoundSpec(
            slots=tuple(f"t{i}" for i in range(cfg["slots"])),
            category_min={"0": 2, "1": 2, "2": 2}, pick=12,
            temperature=0.7, seed=1, mutual_exclusion=(), batches=(),
        )
        pipe = ScalePipeline(
            cfg, spec, scores, Workspace(2048), block_size=256, frontier_depth=8,
            journal=AuditJournal(),
        )
        result = pipe.run()
        self.assertEqual(result.state, PlanState.WORKSPACE_LIMITED)
        self.assertEqual(result.selections, [])


class ScaleGenerationTests(unittest.TestCase):
    def test_scale_candidate_generation_matches_profile(self):
        cfg = load_data()["scale"]
        slots = [f"t{i}" for i in range(cfg["slots"])]
        row = build_scale_candidate(350, cfg, slots)
        cid, cls, category, support, valid, index = row
        self.assertEqual(cid, "350")
        self.assertEqual(cls, str(350 % cfg["class_mod"]))
        self.assertEqual(category, str((350 % cfg["class_mod"]) % cfg["category_mod"]))
        self.assertEqual(
            support,
            tuple(slots[(350 + off) % cfg["slots"]]
                  for off in cfg["candidate_slot_offsets"]),
        )
        self.assertEqual(len(set(support)), len(support))


class AuditTests(unittest.TestCase):
    def test_journal_records_binding_and_sampling_support(self):
        journal = AuditJournal()
        journal.append({"fact": "reservation", "cid": "a", "slot": "t2"})
        journal.append({"fact": "sampling_step", "request_id": "r", "cid": "b"})
        self.assertEqual(journal.slot_binding("t2")["cid"], "a")
        self.assertIsNone(journal.slot_binding("t9"))
        self.assertEqual(len(journal.sampling_support("r")), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
