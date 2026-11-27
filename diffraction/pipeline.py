"""受限内存的规模流水线：外存分数按块读取，不展开候选×槽笛卡尔积。

设计：

1. 分数张量以只读 memmap 持有，按 ``block_size`` 下标块读入活动分数区；
   每块在 fp64 下比较，维护每个对称类的有界前沿。前沿用三类定宽 numpy
   数组承载（fp64 分数、int64 下标、槽位位图），不为每个元素建立 Python
   候选对象，块处理完即释放活动分数区。
2. 槽支持关系压缩成每个候选一个整数位图（规模资料仅 32 槽），全程不构造
   候选×槽矩阵；可完成性在类位图上用紧凑匹配求解器判定。
3. 若前沿截断可能影响判定，触发一次全量复读、放宽深度；预算连最小前沿
   都容纳不下时返回 ``WORKSPACE_LIMITED``，不给出不可靠结论。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audit import AuditJournal
from .compact import CompactMatchingSolver, reach_bits_from_catalog
from .feasibility import FeasibilityContext
from .ingest import build_scale_candidate
from .ranking import greedy_topk, choose_representatives
from .sampling import explore_sample
from .types import Candidate, PlanState, RoundSpec, Selection
from .workspace import Workspace, WorkspaceLimit

# 每条前沿记录的受预算张量：fp64 分数 8 + int64 下标 8 + 槽位图 4
# （32 槽用 uint32 即可表示）。
_RECORD_BYTES = 20


@dataclass
class ScaleResult:
    state: PlanState
    selections: List[Selection]
    class_representatives: Dict[str, str]
    blocked_leaders: List[dict]
    remaining_capacity: Dict[str, List[str]]
    sampling_trace: Optional[dict]
    workspace_peak: int
    workspace_budget: int
    blocks_read: int
    restreams: int


class _ClassFrontier:
    """单个对称类的定宽紧凑前沿（numpy 数组，按稳定名次截断）。"""

    __slots__ = ("scores", "indices", "slotbits", "depth", "_size")

    def __init__(self, depth: int):
        self.depth = depth
        self.scores = np.empty(0, dtype=np.float64)
        self.indices = np.empty(0, dtype=np.int64)
        self.slotbits = np.empty(0, dtype=np.uint32)
        self._size = 0

    def _grow(self) -> None:
        new_cap = min(self.depth, max(1, len(self.scores) * 2))
        self.scores = np.resize(self.scores, new_cap)
        self.indices = np.resize(self.indices, new_cap)
        self.slotbits = np.resize(self.slotbits, new_cap)

    def add(self, score: float, index: int, slotbit: int) -> None:
        # 前沿已满且新分数不高于当前末位时直接丢弃（末位为最低分）。
        if self._size == self.depth:
            tail_score = self.scores[self.depth - 1]
            tail_index = self.indices[self.depth - 1]
            if score < tail_score or (score == tail_score and index > tail_index):
                return
        if self._size == len(self.scores) and self._size < self.depth:
            self._grow()
        # 找到首个「分数更低，或同分且下标更大」的位置插入，保持
        # 分数降序、同分下标（ID 自然序）升序。
        pos = self._size if self._size < self.depth else self.depth - 1
        for j in range(min(self._size, self.depth) - 1, -1, -1):
            prev_score = self.scores[j]
            prev_index = self.indices[j]
            if prev_score > score or (prev_score == score and prev_index < index):
                pos = j + 1
                break
            pos = j
        if self._size < self.depth:
            self._size += 1
        self.scores[pos + 1:self._size] = self.scores[pos:self._size - 1]
        self.indices[pos + 1:self._size] = self.indices[pos:self._size - 1]
        self.slotbits[pos + 1:self._size] = self.slotbits[pos:self._size - 1]
        self.scores[pos] = score
        self.indices[pos] = index
        self.slotbits[pos] = slotbit

    def _shrink_to_fit(self) -> None:
        """裁剪到实际长度，消除倍增扩容留下的容量冗余。"""
        if len(self.scores) != self._size:
            self.scores = self.scores[:self._size].copy()
            self.indices = self.indices[:self._size].copy()
            self.slotbits = self.slotbits[:self._size].copy()

    def __len__(self):
        return self._size

    def materialize(self, cls: str, cfg: dict, slot_names: Sequence[str]) -> List[Candidate]:
        """只为最终进入工作集的前沿行物化候选对象。"""
        out: List[Candidate] = []
        for k in range(self._size):
            index = int(self.indices[k])
            row = build_scale_candidate(index, cfg, slot_names)
            cid, _cls, category, support, valid, _ = row
            out.append(
                Candidate(
                    cid=cid, cls=cls, category=category,
                    slots=frozenset(support), valid=bool(valid), index=index,
                )
            )
        return out


class _StreamingCatalog:
    """从紧凑前沿按需物化候选的目录，接口与 CandidateCatalog 对齐。"""

    def __init__(self, frontiers: Dict[str, _ClassFrontier],
                 cfg: dict, slot_names: Sequence[str]):
        self._frontiers = frontiers
        self._cfg = cfg
        self._slot_names = slot_names
        self._by_id: Dict[str, Candidate] = {}
        self.ordered: List[Candidate] = []
        self._scores: Dict[str, np.float64] = {}
        for cls in sorted(frontiers, key=lambda x: int(x)):
            front = frontiers[cls]
            cands = front.materialize(cls, cfg, slot_names)
            for k, cand in enumerate(cands):
                self._by_id[cand.cid] = cand
                self.ordered.append(cand)
                self._scores[cand.cid] = np.float64(front.scores[k])
        self.ordered_tuple = tuple(self.ordered)

    def get(self, cid: str) -> Candidate:
        return self._by_id[cid]

    def eligible(self) -> List[Candidate]:
        return list(self.ordered_tuple)

    def score(self, c: Candidate) -> np.float64:
        return self._scores[c.cid]


class ScalePipeline:
    """规模资料的单轮选样流水线。"""

    def __init__(
        self,
        scale_cfg: dict,
        spec: RoundSpec,
        score_memmap: np.ndarray,
        workspace: Workspace,
        block_size: int = 1024,
        frontier_depth: int = 8,
        journal: Optional[AuditJournal] = None,
        category_names: Sequence[str] = ("0", "1", "2"),
    ):
        self.cfg = scale_cfg
        self.spec = spec
        self.scores = score_memmap
        self.ws = workspace
        self.block_size = block_size
        self.frontier_depth = frontier_depth
        self.journal = journal or AuditJournal()
        self.slot_names = list(spec.slots)
        self.category_names = tuple(category_names)
        self.total = int(score_memmap.shape[0])
        self.blocks_read = 0
        self.restreams = 0
        self._slot_pos = {s: i for i, s in enumerate(self.slot_names)}
        self._offsets = tuple(scale_cfg["candidate_slot_offsets"])

    def _support_bit(self, index: int) -> int:
        bits = 0
        n_slots = int(self.cfg["slots"])
        for off in self._offsets:
            bits |= 1 << ((index + off) % n_slots)
        return bits

    # ------------------------------------------------------------------ #
    def _stream_frontier(self, index_iter: Sequence[int], depth: int
                         ) -> Dict[str, _ClassFrontier]:
        """按块流读分数，维护类内定宽紧凑前沿。

        工作区按「实际持有的前沿记录数 × 单记录张量字节」动态记账，
        数组增长时申请增量，而不是按类数×深度预占。
        """
        n_classes = int(self.cfg["class_mod"])
        class_mod = n_classes
        frontier: Dict[str, _ClassFrontier] = {}
        idx = np.asarray(index_iter, dtype=np.int64)
        held_records = 0
        for start in range(0, idx.shape[0], self.block_size):
            block_idx = idx[start : start + self.block_size]
            raw_bytes = int(block_idx.shape[0] * self.scores.dtype.itemsize)
            fp64_bytes = int(block_idx.shape[0] * 8)
            with self.ws.scope(raw_bytes + fp64_bytes, purpose="活动分数区"):
                block64 = np.asarray(self.scores[block_idx], dtype=np.float64)
                finite = np.isfinite(block64)
                self.blocks_read += 1
                classes = np.mod(block_idx, class_mod)
                pending = []
                for local in range(block_idx.shape[0]):
                    if not finite[local]:
                        continue
                    global_index = int(block_idx[local])
                    cls = str(int(classes[local]))
                    front = frontier.get(cls)
                    if front is None:
                        front = _ClassFrontier(depth)
                        frontier[cls] = front
                    pending.append((front, float(block64[local]),
                                    global_index, self._support_bit(global_index)))
                # 精确计算本块应用后的净增记录数，仅对净增量申请张量预算。
                for front, score, global_index, bit in pending:
                    front.add(score, global_index, bit)
                new_held = sum(len(f) for f in frontier.values())
                net = new_held - held_records
                if net > 0:
                    self.ws.acquire(net * _RECORD_BYTES, purpose="前沿净增")
                held_records = new_held
        # 裁剪扩容冗余，使常驻张量与记账一致。
        for front in frontier.values():
            front._shrink_to_fit()
        empty = [cl for cl, f in frontier.items() if len(f) == 0]
        for cl in empty:
            del frontier[cl]
        return frontier

    def run(self, mode: str = "topk", limit: Optional[int] = None) -> ScaleResult:
        limit = self.spec.pick if limit is None else limit
        try:
            frontier = self._stream_frontier(np.arange(self.total), self.frontier_depth)
        except WorkspaceLimit:
            return self._limited()

        catalog = _StreamingCatalog(frontier, self.cfg, self.slot_names)
        ctx = self._context(catalog)

        n_classes = len(frontier)
        compact_bytes = n_classes * (self.cfg["slots"] // 8 + 16) + self.cfg["slots"] * 8
        try:
            with self.ws.scope(compact_bytes, purpose="紧凑匹配位图与索引"):
                solver = self._solver(ctx)
                feasible = solver.feasible
        except WorkspaceLimit:
            return self._limited()

        if not feasible:
            ctx, catalog = self._restream_when_truncated(frontier)
            if ctx is None:
                return self._limited()
            try:
                with self.ws.scope(
                    len(ctx.catalog.eligible()) * (self.cfg["slots"] // 8 + 16)
                    + self.cfg["slots"] * 8,
                    purpose="紧凑匹配位图与索引(复读)",
                ):
                    if not self._solver(ctx).feasible:
                        return self._infeasible(ctx, catalog)
            except WorkspaceLimit:
                return self._limited()

        if mode == "sample":
            selections, trace = explore_sample(
                ctx, catalog, limit, self.spec.temperature, self.spec.seed
            )
            trace_dict = {
                "steps": [step.__dict__ for step in trace],
                "seed": self.spec.seed,
                "rng": "PCG64",
                "temperature": self.spec.temperature,
            }
        else:
            selections, _ = greedy_topk(ctx, catalog, limit)
            trace_dict = None

        report = choose_representatives(ctx, catalog)
        capacity = self._capacity_view(ctx, catalog)
        for sel in selections:
            self.journal.append(
                {
                    "fact": "reservation",
                    "request_id": f"scale-{mode}",
                    "cid": sel.cid,
                    "class": sel.cls,
                    "category": sel.category,
                    "slot": sel.slot,
                    "score": sel.score,
                    "mode": mode,
                }
            )
        state = PlanState.OK if len(selections) >= limit else PlanState.INFEASIBLE
        return ScaleResult(
            state=state,
            selections=selections,
            class_representatives={cl: c.cid for cl, c in report.chosen.items()},
            blocked_leaders=report.blocked_leaders,
            remaining_capacity=capacity,
            sampling_trace=trace_dict,
            workspace_peak=self.ws.peak,
            workspace_budget=self.ws.budget,
            blocks_read=self.blocks_read,
            restreams=self.restreams,
        )

    def _context(self, catalog: "_StreamingCatalog") -> FeasibilityContext:
        return FeasibilityContext(
            catalog=catalog,
            slots=self.spec.slots,
            category_min=dict(self.spec.category_min),
            pick=self.spec.pick,
            mutual_exclusion=self.spec.mutual_exclusion,
            reserved=(),
            occupied=frozenset(),
        )

    def _solver(self, ctx: FeasibilityContext) -> CompactMatchingSolver:
        reach, class_category = reach_bits_from_catalog(ctx, ctx.catalog)
        return CompactMatchingSolver(ctx, reach, class_category)

    def _limited(self) -> ScaleResult:
        return ScaleResult(
            state=PlanState.WORKSPACE_LIMITED,
            selections=[],
            class_representatives={},
            blocked_leaders=[],
            remaining_capacity={},
            sampling_trace=None,
            workspace_peak=self.ws.peak,
            workspace_budget=self.ws.budget,
            blocks_read=self.blocks_read,
            restreams=self.restreams,
        )

    def _restream_when_truncated(self, frontier):
        """前沿深度不足时复读全部下标、放宽深度；预算不足返回 None。"""
        self.restreams += 1
        deeper = max(self.frontier_depth * 4, self.spec.pick + 4)
        try:
            bigger = self._stream_frontier(np.arange(self.total), deeper)
        except WorkspaceLimit:
            return None, None
        catalog = _StreamingCatalog(bigger, self.cfg, self.slot_names)
        return self._context(catalog), catalog

    def _infeasible(self, ctx, catalog) -> ScaleResult:
        return ScaleResult(
            state=PlanState.INFEASIBLE,
            selections=[],
            class_representatives={},
            blocked_leaders=[],
            remaining_capacity={s: [] for s in self.spec.slots},
            sampling_trace=None,
            workspace_peak=self.ws.peak,
            workspace_budget=self.ws.budget,
            blocks_read=self.blocks_read,
            restreams=self.restreams,
        )

    def _capacity_view(self, ctx: FeasibilityContext, catalog: "_StreamingCatalog"):
        solver = self._solver(ctx)
        selectable = solver.selectable_classes() if solver.feasible else set()
        view: Dict[str, List[str]] = {}
        for slot in ctx.free_slots:
            view[slot] = sorted(
                (
                    c.cid
                    for c in catalog.eligible()
                    if slot in c.slots and c.cls in selectable
                ),
                key=lambda cid: catalog.get(cid).key(),
            )
        return view
