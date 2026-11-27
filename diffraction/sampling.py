"""温度 Softmax 探索抽样。

口径（exchange.md）：

* 探索以当前已接纳结果为前提，支持域只保留仍能填完本轮义务的候选；
* 按尚可成套的各类代表分数做温度 Softmax，无放回，抽取后重新确定
  槽位可行性；
* 随机流为 NumPy PCG64；候选按 ID 升序分配累积概率区间，抽取值落入
  左闭右开区间；
* 概率以 64 位参考计算，温度为有限正浮点；
* 固定同一请求下从原始权威输入与已成功预留的次序复算，因此候选块
  重排、重传不改变抽样序列。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .feasibility import FeasibilityContext
from .ingest import CandidateCatalog
from .ranking import (
    choose_representatives,
    stable_score_order,
    _bind_slot,
)
from .types import Candidate, Selection


@dataclass
class SamplingStep:
    draw_index: int
    cid: str
    slot: str
    temperature: float
    support: Tuple[str, ...]
    """本次抽取时支持域内的代表候选 ID，按 ID 升序。"""
    probabilities: Dict[str, float]
    uniform: float
    """PCG64 本次产出的 [0,1) 均匀值。"""
    cumulative: List[Tuple[str, float, float]]
    """每个候选的左闭右开累积区间。"""


def softmax64(scores: Sequence[float], temperature: float) -> np.ndarray:
    """64 位参考口径的温度 Softmax（稳定减法在 fp64 完成）。"""
    x = np.asarray(scores, dtype=np.float64) / np.float64(temperature)
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / np.sum(exp)


def explore_sample(
    ctx: FeasibilityContext,
    catalog: CandidateCatalog,
    draws: int,
    temperature: float,
    seed: int,
    pool: Optional[Sequence[Candidate]] = None,
) -> Tuple[List[Selection], List[SamplingStep]]:
    """无放回探索抽样，返回选择与逐步可审计轨迹。"""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须是有限正浮点数")
    rng = np.random.Generator(np.random.PCG64(seed))
    work_pool = list(pool if pool is not None else catalog.eligible())
    live_ctx = ctx
    selections: List[Selection] = []
    trace: List[SamplingStep] = []

    for k in range(draws):
        report = choose_representatives(live_ctx, catalog, work_pool)
        reps = sorted(report.chosen.values(), key=lambda c: c.key())
        if not reps:
            break
        cids = [c.cid for c in reps]
        probs = softmax64([catalog.score(c) for c in reps], temperature)

        uniform = float(rng.random())
        cumulative = []
        total = 0.0
        chosen_pos = len(cids) - 1
        for i, (cid, p) in enumerate(zip(cids, probs)):
            left = total
            total += float(p)
            right = total
            cumulative.append((cid, left, right))
            if left <= uniform < right:
                chosen_pos = i
        # 数值兜底：u 落在最后端点外时归入末项（左闭右开口径）。
        if uniform >= total and cids:
            chosen_pos = len(cids) - 1

        cand = reps[chosen_pos]
        slot = _bind_slot(live_ctx, catalog, work_pool, cand)
        if slot is None:
            # 代表理应可成套；防御：移出后重抽，不消耗额外随机数语义。
            work_pool = [c for c in work_pool if c.cls != cand.cls]
            continue
        sel = Selection(
            cid=cand.cid, cls=cand.cls, category=cand.category, slot=slot,
            score=float(catalog.score(cand)), representative=True,
        )
        selections.append(sel)
        trace.append(
            SamplingStep(
                draw_index=k,
                cid=cand.cid,
                slot=slot,
                temperature=float(temperature),
                support=tuple(cids),
                probabilities={cid: float(p) for cid, p in zip(cids, probs)},
                uniform=uniform,
                cumulative=cumulative,
            )
        )
        live_ctx = FeasibilityContext(
            catalog=catalog,
            slots=live_ctx.slots,
            category_min=live_ctx.category_min,
            pick=live_ctx.pick,
            mutual_exclusion=live_ctx.mutual_exclusion,
            reserved=live_ctx.reserved + (sel,),
            occupied=live_ctx.occupied | frozenset([slot]),
        )
        work_pool = [c for c in work_pool if c.cid != cand.cid and c.cls != cand.cls]

    return selections, trace
