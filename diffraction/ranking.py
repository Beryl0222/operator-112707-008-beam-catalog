"""稳定精度排名、类代表与 TopK 贪心入槽。

口径（exchange.md）：

* 有效代表分数从高到低、同分按候选 ID 升序；
* 类代表是「仍能放进某个合法完整集合的该类最高分」候选，因此一个类的
  最高分成员可能被阻塞，而同类的另一成员成为代表；
* 在当前前缀中每次取首个可完成候选；
* 已预留资源不挪动，排名允许缩小或扩充前缀，但本轮预留照计；
* 所有分数比较在 fp64 下进行（fp16->fp64 为精确转换）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .compact import CompactMatchingSolver, reach_bits_from_catalog
from .feasibility import (
    BacktrackingSolver,
    FeasibilityContext,
    is_completable,
)
from .ingest import CandidateCatalog
from .types import Candidate, Selection


def _compact_solver(ctx: FeasibilityContext) -> CompactMatchingSolver:
    reach, class_category = reach_bits_from_catalog(ctx, ctx.catalog)
    return CompactMatchingSolver(ctx, reach, class_category)


def stable_score_order(catalog: CandidateCatalog, cands: Sequence[Candidate]):
    """分数降序、ID 自然升序的稳定排序（fp64 比较）。"""
    return sorted(
        cands,
        key=lambda c: (-float(catalog.score(c)), c.key()),
    )


def class_members(catalog: CandidateCatalog) -> Dict[str, List[Candidate]]:
    groups: Dict[str, List[Candidate]] = {}
    for c in catalog.eligible():
        groups.setdefault(c.cls, []).append(c)
    for members in groups.values():
        members.sort(key=lambda c: (-float(catalog.score(c)), c.key()))
    return groups


@dataclass
class RepresentativeReport:
    chosen: Dict[str, Candidate]
    """本轮采用的类代表（可进入某个合法完整集合的最高分成员）。"""
    blocked_leaders: List[dict]
    """类内最高分无法入槽/无法成套时的替代说明。"""


def choose_representatives(
    ctx: FeasibilityContext,
    catalog: CandidateCatalog,
    pool: Optional[Sequence[Candidate]] = None,
) -> RepresentativeReport:
    """确定每个仍可承诺类的代表候选。

    含互斥（小资料）：逐候选做回溯强制检查。
    无互斥（规模）：在单个最大流残量网络上取可选候选集合，类内按
    稳定名次选第一个可选者，只建一次网络。
    """
    groups = class_members(catalog)
    reserved_classes = {s.cls for s in ctx.reserved}
    chosen: Dict[str, Candidate] = {}
    blocked: List[dict] = []

    if not ctx.mutual_exclusion:
        solver = _compact_solver(ctx)
        if not solver.feasible:
            return RepresentativeReport(chosen={}, blocked_leaders=[])
        selectable = solver.selectable_classes()
        for cls, members in groups.items():
            if cls in reserved_classes:
                continue
            leader = members[0]
            rep = next((m for m in members if m.cls in selectable), None)
            if rep is None:
                blocked.append(
                    {
                        "class": cls,
                        "leader": leader.cid,
                        "leader_slots": sorted(leader.slots),
                        "alternative": None,
                    }
                )
                continue
            chosen[cls] = rep
            if rep.cid != leader.cid:
                blocked.append(
                    {
                        "class": cls,
                        "leader": leader.cid,
                        "leader_slots": sorted(leader.slots),
                        "alternative": rep.cid,
                        "alternative_slots": sorted(rep.slots),
                    }
                )
        return RepresentativeReport(chosen=chosen, blocked_leaders=blocked)

    # 含互斥：回溯路径，逐候选强制。
    work_pool = list(pool if pool is not None else catalog.eligible())
    for cls, members in groups.items():
        if cls in reserved_classes:
            continue
        leader = members[0]
        rep: Optional[Candidate] = None
        for cand in members:
            if _candidate_completable_backtrack(ctx, work_pool, cand):
                rep = cand
                break
        if rep is None:
            blocked.append(
                {
                    "class": cls,
                    "leader": leader.cid,
                    "leader_slots": sorted(leader.slots),
                    "alternative": None,
                }
            )
            continue
        chosen[cls] = rep
        if rep.cid != leader.cid:
            blocked.append(
                {
                    "class": cls,
                    "leader": leader.cid,
                    "leader_slots": sorted(leader.slots),
                    "alternative": rep.cid,
                    "alternative_slots": sorted(rep.slots),
                }
            )
    return RepresentativeReport(chosen=chosen, blocked_leaders=blocked)


def _candidate_completable_backtrack(
    ctx: FeasibilityContext,
    pool: Sequence[Candidate],
    cand: Candidate,
) -> bool:
    # 互斥：候选所属类与已预留/已选类冲突时直接不可成套。
    chosen_classes = {s.cls for s in ctx.reserved}
    if ctx.violates_mutex(chosen_classes, cand.cls):
        return False
    free = [s for s in ctx.slots if s not in ctx.occupied and s in cand.slots]
    for slot in free:
        forced = Selection(
            cid=cand.cid, cls=cand.cls, category=cand.category, slot=slot,
            score=float(ctx.catalog.score(cand)), representative=True,
        )
        sub = FeasibilityContext(
            catalog=ctx.catalog,
            slots=ctx.slots,
            category_min=ctx.category_min,
            pick=ctx.pick,
            mutual_exclusion=ctx.mutual_exclusion,
            reserved=ctx.reserved + (forced,),
            occupied=ctx.occupied | frozenset([slot]),
        )
        if BacktrackingSolver(sub).solve(pool) is not None:
            return True
    return False


def greedy_topk(
    ctx: FeasibilityContext,
    catalog: CandidateCatalog,
    limit: int,
    pool: Optional[Sequence[Candidate]] = None,
) -> Tuple[List[Selection], RepresentativeReport]:
    """在当前前缀上贪心取 ``limit`` 个可完成候选并绑定槽位。

    每轮重新确定类代表，按展示次序（分数降序、ID 升序）取首个仍可
    完成者；槽位按公布顺序选第一个保持前缀可完成的槽。任何一步无候选
    可完成时提前停止，由调用方据返回数量判定 INFEASIBLE。
    """
    work_pool = list(pool if pool is not None else catalog.eligible())
    picks: List[Selection] = []
    report = choose_representatives(ctx, catalog, work_pool)
    live_ctx = ctx

    while len(picks) < limit:
        report = choose_representatives(live_ctx, catalog, work_pool)
        reps = list(report.chosen.values())
        if not reps:
            break
        reps = stable_score_order(catalog, reps)
        cand = reps[0]
        slot = _bind_slot(live_ctx, catalog, work_pool, cand)
        if slot is None:
            # 理论上代表即可完成候选；防御性处理：跳过该类再试。
            work_pool = [c for c in work_pool if c.cls != cand.cls]
            continue
        sel = Selection(
            cid=cand.cid, cls=cand.cls, category=cand.category, slot=slot,
            score=float(catalog.score(cand)), representative=True,
        )
        picks.append(sel)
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

    return picks, report


def _bind_slot(
    ctx: FeasibilityContext,
    catalog: CandidateCatalog,
    pool: Sequence[Candidate],
    cand: Candidate,
) -> Optional[str]:
    """按槽位公布顺序选第一个保持可完成的支持槽。"""
    candidates = [s for s in ctx.slots if s in cand.slots and s not in ctx.occupied]
    for slot in candidates:
        forced = Selection(
            cid=cand.cid, cls=cand.cls, category=cand.category, slot=slot,
            score=float(catalog.score(cand)), representative=True,
        )
        sub = FeasibilityContext(
            catalog=catalog,
            slots=ctx.slots,
            category_min=ctx.category_min,
            pick=ctx.pick,
            mutual_exclusion=ctx.mutual_exclusion,
            reserved=ctx.reserved + (forced,),
            occupied=ctx.occupied | frozenset([slot]),
        )
        if is_completable(sub, pool):
            return slot
    return None


def remaining_capacity_view(
    ctx: FeasibilityContext,
    catalog: CandidateCatalog,
    pool: Sequence[Candidate],
) -> Dict[str, List[str]]:
    """空闲槽 -> 仍与其兼容、且仍可能成套的候选 ID（ID 升序）。"""
    free = [s for s in ctx.slots if s not in ctx.occupied]
    reserved_classes = {x.cls for x in ctx.reserved}
    alive = [
        c
        for c in pool
        if c.cls not in reserved_classes and (c.slots & set(free))
    ]
    if not ctx.mutual_exclusion:
        solver = _compact_solver(ctx)
        selectable = solver.selectable_classes() if solver.feasible else set()
    else:
        selectable = {
            c.cls
            for c in stable_score_order(catalog, alive)
            if _candidate_completable_backtrack(ctx, pool, c)
        }
    view: Dict[str, List[str]] = {}
    for slot in free:
        compatible = sorted(
            (
                c.cid
                for c in alive
                if slot in c.slots and c.cls in selectable
            ),
            key=lambda cid: catalog.get(cid).key(),
        )
        view[slot] = compatible
    return view
