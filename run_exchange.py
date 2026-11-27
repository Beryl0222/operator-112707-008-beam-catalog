"""重放 samples/request.json 的交换事件，并执行规模流水线。

用法（仓库根目录）：

    python3 -I run_exchange.py

输出写入 outputs/（与不可信输入目录 samples/ 分离），审计为 JSONL。
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diffraction.audit import AuditJournal
from diffraction.engine import SelectionEngine
from diffraction.ingest import build_scale_candidate
from diffraction.pipeline import ScalePipeline
from diffraction.types import RoundSpec
from diffraction.workspace import Workspace

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
OUTPUTS = ROOT / "outputs"


def load_request() -> dict:
    return json.loads((SAMPLES / "request.json").read_text(encoding="utf-8"))


def build_engine(data: dict, scores: np.ndarray, journal: AuditJournal) -> SelectionEngine:
    season = data["season"]
    spec = RoundSpec(
        slots=tuple(season["slots"]),
        category_min=dict(season["category_min"]),
        pick=int(season["pick"]),
        temperature=float(season["temperature"]),
        seed=int(season["seed"]),
        mutual_exclusion=tuple(
            frozenset(pair) for pair in season.get("mutual_exclusion", [])
        ),
        batches=tuple(season["batches"] if "batches" in season else data["chunks"].keys()),
    )
    if not spec.batches:
        spec.batches = tuple(data["chunks"].keys())
    return SelectionEngine(spec, scores, journal=journal, workspace=Workspace(data["budget"]))


def rows_for_chunk(data: dict, batch_id: str):
    """把块内的候选下标还原成带权威下标的候选行。"""
    rows = []
    for index in data["chunks"][batch_id]:
        cid, cls, category, slots, valid = data["candidates"][index]
        rows.append((cid, cls, category, list(slots), valid, index))
    return rows


def result_to_dict(result) -> dict:
    payload = asdict(result)
    payload["state"] = result.state.value
    payload["selections"] = [asdict(s) for s in result.selections]
    return payload


def replay_season(data: dict) -> dict:
    scores = np.load(SAMPLES / "score.npy", mmap_mode="r", allow_pickle=False)
    journal = AuditJournal(OUTPUTS / "season_audit.jsonl")
    engine = build_engine(data, scores, journal)
    previews = {}
    confirms = {}

    for event in data["events"]:
        op = event["op"]
        if op == "chunk":
            engine.receive_chunk(event["id"], rows_for_chunk(data, event["id"]))
        elif op == "preview":
            req = event["request"]
            if req == "incomplete":
                previews[req] = engine.preview(req)
            else:
                previews[req] = engine.preview(req)
        elif op == "slot_reserve_external":
            engine.external_reserve(event["slot"])
        elif op == "confirm":
            req = event["preview"]
            confirms[req] = engine.confirm(req)
        else:
            raise ValueError(f"未知事件 {op}")

    # 同一权威输入上的探索抽样演示：用独立引擎复现到「候选已齐、尚未
    # 确认」的同一前缀，保证有完整槽位义务可填，不影响已确认预留。
    explore_engine = build_engine(data, scores, AuditJournal())
    for bid in data["chunks"]:
        explore_engine.receive_chunk(bid, rows_for_chunk(data, bid))
    sample_preview = explore_engine.preview("explore-1", mode="sample")

    report = {
        "previews": {k: result_to_dict(v) for k, v in previews.items()},
        "confirms": {k: result_to_dict(v) for k, v in confirms.items()},
        "exploration": result_to_dict(sample_preview),
        "audit_tail": journal.records,
    }
    (OUTPUTS / "season_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return report, previews, confirms


def run_scale(data: dict) -> dict:
    cfg = data["scale"]
    long_scores = np.load(SAMPLES / "long_score.npy", mmap_mode="r", allow_pickle=False)
    slot_names = [f"t{i}" for i in range(cfg["slots"])]
    spec = RoundSpec(
        slots=tuple(slot_names),
        category_min={"0": 2, "1": 2, "2": 2},
        pick=12,
        temperature=0.7,
        seed=int(cfg["seed"]),
        mutual_exclusion=(),
        batches=(),
    )
    ws = Workspace(cfg["budget"])
    journal = AuditJournal(OUTPUTS / "scale_audit.jsonl")
    pipeline = ScalePipeline(
        scale_cfg=cfg,
        spec=spec,
        score_memmap=long_scores,
        workspace=ws,
        journal=journal,
        block_size=256,
        frontier_depth=8,
    )
    topk = pipeline.run(mode="topk")
    sampled = ScalePipeline(
        scale_cfg=cfg, spec=spec, score_memmap=long_scores,
        workspace=Workspace(cfg["budget"]), block_size=256, frontier_depth=8,
    ).run(mode="sample")

    payload = {
        "topk": {
            "state": topk.state.value,
            "selections": [asdict(s) for s in topk.selections],
            "class_representatives": topk.class_representatives,
            "blocked_leaders": topk.blocked_leaders,
            "workspace_peak": topk.workspace_peak,
            "workspace_budget": topk.workspace_budget,
            "blocks_read": topk.blocks_read,
            "restreams": topk.restreams,
        },
        "sample": {
            "state": sampled.state.value,
            "selections": [asdict(s) for s in sampled.selections],
            "trace_first_step": (
                sampled.sampling_trace["steps"][0]
                if sampled.sampling_trace and sampled.sampling_trace["steps"]
                else None
            ),
            "workspace_peak": sampled.workspace_peak,
            "blocks_read": sampled.blocks_read,
        },
    }
    (OUTPUTS / "scale_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    data = load_request()
    season, previews, confirms = replay_season(data)
    scale = run_scale(data)
    print("=== 小资料事件重放 ===")
    for name, res in previews.items():
        print(f"preview {name}: state={res.state.value} selections={[s.cid for s in res.selections]}")
    for name, res in confirms.items():
        print(f"confirm {name}: state={res.state.value} selections={[s.cid for s in res.selections]}")
    print("exploration:", season["exploration"]["state"])
    print("=== 规模流水线 ===")
    print("topk:", scale["topk"]["state"], "选", len(scale["topk"]["selections"]),
          "工作区峰值", scale["topk"]["workspace_peak"], "/", scale["topk"]["workspace_budget"])
    print("sample:", scale["sample"]["state"], "选", len(scale["sample"]["selections"]))


if __name__ == "__main__":
    main()
