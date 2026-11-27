"""轮次状态机：分块接收、预览、外部占用与确认协议。

协议要点（exchange.md）：

* 未齐全的版本可供预览，但块全部收到之前不能预留；
* 旧预览仅在所用候选版本与槽位版本一致时才能兑现；
* 同一时段被另一操作员占走后，原预览不能直接兑现：返回受影响冲突
  与重新选择所依据的剩余容量，已成功预留的其它研究不撤回；
* 排名允许缩小或扩充当前前缀，但已预留的本轮候选照计。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audit import AuditJournal
from .feasibility import (
    FeasibilityContext,
    explain_infeasible,
    is_completable,
)
from .ingest import (
    CandidateCatalog,
    ChunkAssembler,
    ChunkConflict,
    ScoreView,
    slot_version,
)
from .ranking import (
    greedy_topk,
    remaining_capacity_view,
    choose_representatives,
)
from .sampling import explore_sample
from .types import (
    Conflict,
    PlanState,
    PreviewResult,
    RoundSpec,
    Selection,
)
from .workspace import Workspace, WorkspaceLimit


@dataclass
class _StoredPreview:
    request_id: str
    candidate_version: str
    slot_version: str
    selections: Tuple[Selection, ...]
    limit: int
    mode: str
    sampling_steps: Tuple[dict, ...] = ()


class SelectionEngine:
    """一轮实验的选样状态机（小资料/完整候选表路径）。"""

    def __init__(
        self,
        spec: RoundSpec,
        scores: np.ndarray,
        journal: Optional[AuditJournal] = None,
        workspace: Optional[Workspace] = None,
    ):
        self.spec = spec
        self.assembler = ChunkAssembler(spec.batches)
        self.score_view = ScoreView(scores)
        self.journal = journal or AuditJournal()
        self.workspace = workspace or Workspace(budget=1 << 30)
        self.reserved: List[Selection] = []
        self.external: set = set()
        self._catalog: Optional[CandidateCatalog] = None
        self._previews: Dict[str, _StoredPreview] = {}
        self._candidate_version: Optional[str] = None

    # ------------------------------------------------------------------ #
    # 分块接收
    # ------------------------------------------------------------------ #
    def receive_chunk(self, batch_id: str, rows: Sequence[tuple], revised: bool = False) -> bool:
        changed = self.assembler.add_chunk(batch_id, rows, revised=revised)
        if changed:
            self._catalog = None
            self._candidate_version = None
        return changed

    @property
    def complete(self) -> bool:
        return self.assembler.complete

    def _catalog_locked(self) -> CandidateCatalog:
        if self._catalog is None:
            rows = self.assembler.ordered_rows()
            self._catalog = CandidateCatalog(rows, self.score_view)
            self._candidate_version = self.assembler.candidate_version()
        return self._catalog

    def candidate_version(self) -> Optional[str]:
        if not self.complete:
            return self.assembler.candidate_version()
        self._catalog_locked()
        return self._candidate_version

    def current_slot_version(self) -> str:
        return slot_version(s for s in self.spec.slots if s not in self.external)

    # ------------------------------------------------------------------ #
    # 上下文
    # ------------------------------------------------------------------ #
    def _context(self) -> FeasibilityContext:
        occupied = frozenset(self.external) | frozenset(s.slot for s in self.reserved)
        return FeasibilityContext(
            catalog=self._catalog_locked(),
            slots=self.spec.slots,
            category_min=dict(self.spec.category_min),
            pick=self.spec.pick,
            mutual_exclusion=self.spec.mutual_exclusion,
            reserved=tuple(self.reserved),
            occupied=occupied,
        )

    # ------------------------------------------------------------------ #
    # 外部占用
    # ------------------------------------------------------------------ #
    def external_reserve(self, slot: str) -> Conflict:
        if slot not in self.spec.slots:
            raise KeyError(f"未知槽位 {slot}")
        self.external.add(slot)
        self.journal.append(
            {"fact": "external_occupation", "slot": slot, "slot_version": self.current_slot_version()}
        )
        binding = self.journal.slot_binding(slot)
        if binding is not None:
            # 已预留槽被外部占走属于协议违例；本实现把外部事件仅作用于
            # 未确认预览，已确认预留不会被撤回，这里给出显式冲突。
            return Conflict(
                kind="reservation",
                detail=f"槽 {slot} 已绑定候选 {binding['cid']}，外部占用不能撤回已确认预留",
                slots=(slot,),
                cids=(binding["cid"],),
            )
        return Conflict(
            kind="reservation",
            detail=f"槽 {slot} 已被其他操作员占用，未确认预览需重新选择",
            slots=(slot,),
        )

    # ------------------------------------------------------------------ #
    # 预览
    # ------------------------------------------------------------------ #
    def preview(
        self,
        request_id: str,
        limit: Optional[int] = None,
        mode: str = "topk",
    ) -> PreviewResult:
        limit = self.spec.pick if limit is None else limit
        missing = self.assembler.missing
        base = PreviewResult(
            request_id=request_id,
            state=PlanState.OK,
            limit=limit,
            missing_batches=missing,
            candidate_version=self.assembler.candidate_version(),
            slot_version=self.current_slot_version(),
        )
        if missing:
            base.state = PlanState.INCOMPLETE
            base.conflicts.append(
                Conflict(
                    kind="incomplete",
                    detail=f"批次未齐：缺失 {list(missing)}，预览仅供参考、不能预留",
                )
            )
            # 未齐预览同样登记，使确认时能识别并以 INCOMPLETE 拒绝，而不是
            # 报「预览不存在」。
            self._previews[request_id] = _StoredPreview(
                request_id=request_id,
                candidate_version=base.candidate_version or "",
                slot_version=base.slot_version or "",
                selections=(),
                limit=limit,
                mode=mode,
            )
            return self._fill_view(base)

        try:
            ctx = self._context()
            catalog = self._catalog_locked()
            pool = catalog.eligible()
            sampling_steps = ()
            if mode == "sample":
                selections, trace = explore_sample(
                    ctx, catalog, limit, self.spec.temperature, self.spec.seed, pool
                )
                sampling_steps = tuple(step.__dict__ for step in trace)
                base.sampling_trace = {
                    "steps": list(sampling_steps),
                    "seed": self.spec.seed,
                    "rng": "PCG64",
                    "temperature": self.spec.temperature,
                }
            else:
                selections, _ = greedy_topk(ctx, catalog, limit, pool)

            base.selections = list(selections)
            report = choose_representatives(ctx, catalog, pool)
            base.class_representatives = {
                cl: c.cid for cl, c in sorted(report.chosen.items())
            }
            base.blocked_leaders = report.blocked_leaders

            if len(selections) < limit or not self._prefix_completable(ctx, selections):
                base.state = PlanState.INFEASIBLE
                base.conflicts.extend(self._conflicts(ctx, pool, selections))
            self._previews[request_id] = _StoredPreview(
                request_id=request_id,
                candidate_version=base.candidate_version or "",
                slot_version=base.slot_version or "",
                selections=tuple(selections),
                limit=limit,
                mode=mode,
                sampling_steps=sampling_steps,
            )
            return self._fill_view(base)
        except WorkspaceLimit as exc:
            base.state = PlanState.WORKSPACE_LIMITED
            base.conflicts.append(
                Conflict(kind="workspace", detail=str(exc), slots=(), cids=(), classes=())
            )
            return base

    def _prefix_completable(self, ctx: FeasibilityContext, selections: Sequence[Selection]) -> bool:
        if not selections:
            return is_completable(ctx, ctx.catalog.eligible())
        occupied = ctx.occupied | frozenset(s.slot for s in selections)
        sub = FeasibilityContext(
            catalog=ctx.catalog,
            slots=ctx.slots,
            category_min=ctx.category_min,
            pick=ctx.pick,
            mutual_exclusion=ctx.mutual_exclusion,
            reserved=ctx.reserved + tuple(selections),
            occupied=occupied,
        )
        return is_completable(sub, ctx.catalog.eligible())

    def _conflicts(self, ctx, pool, selections) -> List[Conflict]:
        occupied = ctx.occupied | frozenset(s.slot for s in selections)
        probe = FeasibilityContext(
            catalog=ctx.catalog,
            slots=ctx.slots,
            category_min=ctx.category_min,
            pick=ctx.pick,
            mutual_exclusion=ctx.mutual_exclusion,
            reserved=ctx.reserved + tuple(selections),
            occupied=occupied,
        )
        return explain_infeasible(probe, pool)

    def _fill_view(self, result: PreviewResult) -> PreviewResult:
        if not self.complete:
            result.remaining_capacity = {
                s: [] for s in self.spec.slots if s not in self.external
            }
            return result
        ctx = self._context()
        pool = ctx.catalog.eligible()
        result.remaining_capacity = remaining_capacity_view(ctx, ctx.catalog, pool)
        return result

    # ------------------------------------------------------------------ #
    # 确认
    # ------------------------------------------------------------------ #
    def confirm(self, request_id: str) -> PreviewResult:
        stored = self._previews.get(request_id)
        result = PreviewResult(
            request_id=request_id,
            state=PlanState.INFEASIBLE,
            candidate_version=self.candidate_version(),
            slot_version=self.current_slot_version(),
        )
        if stored is None:
            result.conflicts.append(
                Conflict(kind="reservation", detail=f"预览 {request_id} 不存在，无法确认")
            )
            return result
        # 未齐全的版本任何时候都不能预留，优先于版本/槽位检查。
        if self.assembler.missing:
            result.state = PlanState.INCOMPLETE
            result.conflicts.append(
                Conflict(
                    kind="incomplete",
                    detail=f"批次未齐：{list(self.assembler.missing)}，不能预留",
                )
            )
            return result

        version_conflicts: List[Conflict] = []
        if stored.candidate_version != self.candidate_version():
            version_conflicts.append(
                Conflict(
                    kind="reservation",
                    detail=(
                        f"候选版本变化：预览基于 {stored.candidate_version}，"
                        f"当前 {self.candidate_version()}，原预览不能兑现"
                    ),
                )
            )
        if stored.slot_version != self.current_slot_version():
            stolen = sorted(
                self.external - {s.slot for s in self.reserved}
            )
            affected = tuple(
                sel.cid for sel in stored.selections if sel.slot in self.external
            )
            version_conflicts.append(
                Conflict(
                    kind="reservation",
                    detail=(
                        f"槽位版本变化：预览基于 {stored.slot_version}，当前 "
                        f"{self.current_slot_version()}；被占槽 {stolen}，"
                        f"受影响候选 {list(affected)}"
                    ),
                    slots=tuple(stolen),
                    cids=affected,
                )
            )
        if version_conflicts:
            result.state = PlanState.INFEASIBLE
            result.conflicts.extend(version_conflicts)
            # 重新选择所依据的剩余容量（已预留研究保持不变）。
            ctx = self._context()
            result.remaining_capacity = remaining_capacity_view(
                ctx, ctx.catalog, ctx.catalog.eligible()
            )
            result.class_representatives = {
                cl: c.cid
                for cl, c in choose_representatives(ctx, ctx.catalog).chosen.items()
            }
            return result

        # 版本一致：兑现预览中的选择（逐条校验槽仍空闲）。
        ctx = self._context()
        pool = ctx.catalog.eligible()
        made: List[Selection] = []
        for sel in stored.selections:
            if sel.slot in self.external or sel.slot in {s.slot for s in self.reserved}:
                result.state = PlanState.INFEASIBLE
                result.conflicts.append(
                    Conflict(
                        kind="reservation",
                        detail=f"槽 {sel.slot} 在确认时已不可承诺，候选 {sel.cid} 被拒绝",
                        slots=(sel.slot,),
                        cids=(sel.cid,),
                    )
                )
                break
            self.reserved.append(sel)
            made.append(sel)
            self.journal.append(
                {
                    "fact": "reservation",
                    "request_id": request_id,
                    "cid": sel.cid,
                    "class": sel.cls,
                    "category": sel.category,
                    "slot": sel.slot,
                    "score": sel.score,
                    "candidate_version": stored.candidate_version,
                    "slot_version": stored.slot_version,
                    "mode": stored.mode,
                }
            )
        if not result.conflicts and stored.sampling_steps:
            # 抽样确认后，把每一步的支持域、概率与随机数落审计，供后续回看。
            for step in stored.sampling_steps:
                self.journal.append(
                    {
                        "fact": "sampling_step",
                        "request_id": request_id,
                        "candidate_version": stored.candidate_version,
                        "slot_version": stored.slot_version,
                        **step,
                    }
                )
        result.selections = list(self.reserved)
        if not result.conflicts:
            result.state = PlanState.OK
            result.limit = stored.limit
            result.class_representatives = {
                cl: c.cid
                for cl, c in choose_representatives(self._context(), self._catalog_locked()).chosen.items()
            }
        result.remaining_capacity = remaining_capacity_view(
            self._context(), self._catalog_locked(), pool
        )
        return result

    def audit_lookup_slot(self, slot: str):
        return self.journal.slot_binding(slot)
