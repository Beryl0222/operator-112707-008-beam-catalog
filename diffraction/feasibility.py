"""可完成性判定：前缀 + 候选池能否扩展成满足全部约束的完整集合。

两条求解路径：

* :class:`BacktrackingSolver` —— 带互斥/席位/容量剪枝的回溯，用于小资料
  与含互斥的轮次，能直接产出可解释冲突；
* :class:`FlowSolver` —— 带类别席位下界的最大流（Dinic），用于规模资料
  （无互斥）。在最大流的残量网络上判定单个候选能否进入某个最优合法
  集合，避免对每个候选重建网络。

两条路径都不构造候选×槽的笛卡尔矩阵：候选支持槽以稀疏集合表示，建图
时只展开候选各自声明的支持边。
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .types import Candidate, Conflict, Selection


@dataclass
class FeasibilityContext:
    """一次可完成性判定的固定环境。"""

    catalog: "object"
    slots: Tuple[str, ...]
    category_min: Dict[str, int]
    pick: int
    mutual_exclusion: Tuple[FrozenSet[str], ...]
    reserved: Tuple[Selection, ...]
    """本轮已成功预留、不可挪动的选择。"""
    occupied: FrozenSet[str]
    """外部占用 + 预留所占的槽。"""
    workspace: "object | None" = None
    """可选工作区记账器；规模流水线用于约束建流临时张量。"""

    @property
    def free_slots(self) -> Tuple[str, ...]:
        return tuple(s for s in self.slots if s not in self.occupied)

    def classes_in_play(self, pool: Sequence[Candidate]) -> Set[str]:
        classes = {c.cls for c in pool}
        classes.update(s.cls for s in ctx_reserved_classes(self.reserved))
        return classes

    def violates_mutex(self, chosen_classes: Set[str], cls: str) -> bool:
        for pair in self.mutual_exclusion:
            if cls in pair and bool(pair & chosen_classes):
                return True
        return False


def ctx_reserved_classes(reserved: Sequence[Selection]) -> List[str]:
    return [s.cls for s in reserved]


# --------------------------------------------------------------------------- #
# 纯 Python Dinic
# --------------------------------------------------------------------------- #


class _Dinic:
    """边以 [to, rev, cap] 可变列表存储的 Dinic。"""

    def __init__(self, n: int):
        self.n = n
        self.graph: List[List[List[int]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int) -> Tuple[int, int]:
        fwd = [v, len(self.graph[v]), cap]
        rev = [u, len(self.graph[u]), 0]
        self.graph[u].append(fwd)
        self.graph[v].append(rev)
        return u, len(self.graph[u]) - 1

    def max_flow(self, s: int, t: int, limit: Optional[int] = None) -> int:
        flow = 0
        n = self.n
        while True:
            level = [-1] * n
            level[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v, _rev, cap in self.graph[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] < 0:
                return flow
            it = [0] * n

            def dfs(u: int, pushed: int) -> int:
                if u == t:
                    return pushed
                while it[u] < len(self.graph[u]):
                    edge = self.graph[u][it[u]]
                    v, rev, cap = edge
                    if cap > 0 and level[v] == level[u] + 1:
                        d = dfs(v, min(pushed, cap))
                        if d:
                            edge[2] -= d
                            self.graph[v][rev][2] += d
                            return d
                    it[u] += 1
                return 0

            while True:
                if limit is not None and flow >= limit:
                    return flow
                pushed = dfs(s, (limit - flow) if limit is not None else 10**18)
                if not pushed:
                    break
                flow += pushed
        return flow

    def reachable(self, source: int) -> Set[int]:
        seen = {source}
        q = deque([source])
        while q:
            u = q.popleft()
            for v, _rev, cap in self.graph[u]:
                if cap > 0 and v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def can_reach(self, sink: int) -> Set[int]:
        """反图上从 sink 可达的节点，即正图能到 sink 的节点。"""
        rev_graph: List[List[int]] = [[] for _ in range(self.n)]
        for u in range(self.n):
            for v, _r, cap in self.graph[u]:
                if cap > 0:
                    rev_graph[v].append(u)
        seen = {sink}
        q = deque([sink])
        while q:
            u = q.popleft()
            for w in rev_graph[u]:
                if w not in seen:
                    seen.add(w)
                    q.append(w)
        return seen


# --------------------------------------------------------------------------- #
# 小规模回溯（含互斥）
# --------------------------------------------------------------------------- #


class BacktrackingSolver:
    """槽位指派回溯：每槽至多一个候选、每类至多一个候选。"""

    def __init__(self, ctx: FeasibilityContext):
        self.ctx = ctx

    def solve(self, pool: Sequence[Candidate]) -> Optional[Dict[str, str]]:
        ctx = self.ctx
        reserved_classes = {s.cls for s in ctx.reserved}
        by_class: Dict[str, List[Candidate]] = defaultdict(list)
        for c in pool:
            if c.cls not in reserved_classes:
                by_class[c.cls].append(c)
        for members in by_class.values():
            members.sort(key=lambda c: (-float(ctx.catalog.score(c)), c.key()))

        assignment: Dict[str, str] = {s.slot: s.cid for s in ctx.reserved}
        chosen_classes: Set[str] = set(reserved_classes)
        cat_counts: Dict[str, int] = defaultdict(int)
        for s in ctx.reserved:
            cat_counts[s.category] += 1

        total = ctx.pick
        free = list(ctx.free_slots)
        if len(free) < total - len(ctx.reserved):
            return None

        support_order = {
            c.cid: [s for s in ctx.slots if s in c.slots and s not in ctx.occupied]
            for members in by_class.values()
            for c in members
        }

        def recurse(remaining: List[str]) -> bool:
            chosen_so_far = len(assignment)
            if chosen_so_far == total:
                return all(cat_counts[cat] >= m for cat, m in ctx.category_min.items())
            # 席位下限剪枝。
            slots_left = total - chosen_so_far
            for cat, minimum in ctx.category_min.items():
                if minimum - cat_counts[cat] > slots_left:
                    return False
            if not remaining:
                return False

            def mrv_key(cl: str) -> Tuple[int, str]:
                usable = 0
                for c in by_class[cl]:
                    if not ctx.violates_mutex(chosen_classes, cl):
                        usable += sum(1 for s in support_order[c.cid] if s not in assignment)
                return (usable, cl)

            remaining.sort(key=mrv_key)
            head, tail = remaining[0], remaining[1:]
            if not ctx.violates_mutex(chosen_classes, head):
                for cand in by_class[head]:
                    for slot in support_order[cand.cid]:
                        if slot in assignment:
                            continue
                        assignment[slot] = cand.cid
                        chosen_classes.add(head)
                        cat_counts[cand.category] += 1
                        if recurse(list(tail)):
                            return True
                        cat_counts[cand.category] -= 1
                        chosen_classes.discard(head)
                        del assignment[slot]
            # 该类可整体放弃（下限不是上限）。
            return recurse(list(tail))

        if recurse(list(by_class.keys())):
            return dict(assignment)
        return None

    def explain(self, pool: Sequence[Candidate]) -> List[Conflict]:
        ctx = self.ctx
        conflicts: List[Conflict] = []
        free = set(ctx.free_slots)

        for c in pool:
            if not (c.slots & free):
                conflicts.append(
                    Conflict(
                        kind="blocked_candidate",
                        detail=f"候选 {c.cid} 的支持槽 {sorted(c.slots)} 均不可承诺",
                        cids=(c.cid,),
                        slots=tuple(sorted(c.slots - free)),
                        classes=(c.cls,),
                    )
                )

        cat_counts: Dict[str, int] = defaultdict(int)
        for s in ctx.reserved:
            cat_counts[s.category] += 1
        reserved_classes = {s.cls for s in ctx.reserved}
        for cat, minimum in ctx.category_min.items():
            deficit = minimum - cat_counts[cat]
            if deficit <= 0:
                continue
            reachable: Set[str] = set()
            classes_seen: Set[str] = set()
            for c in pool:
                if c.category != cat or c.cls in reserved_classes:
                    continue
                reachable.update(c.slots & free)
                classes_seen.add(c.cls)
            if len(reachable) < deficit or len(classes_seen) < deficit:
                conflicts.append(
                    Conflict(
                        kind="category_min",
                        detail=(
                            f"类别 {cat} 尚缺 {deficit} 席，但不同类代表仅 "
                            f"{len(classes_seen)} 个、兼容空闲槽 {len(reachable)} 个"
                        ),
                        slots=tuple(sorted(reachable)),
                    )
                )

        chosen_classes = {s.cls for s in ctx.reserved}
        for pair in ctx.mutual_exclusion:
            present = [
                cl
                for cl in pair
                if cl in chosen_classes or any(c.cls == cl for c in pool)
            ]
            if len(present) == 2:
                conflicts.append(
                    Conflict(
                        kind="mutual_exclusion",
                        detail=f"互斥类 {sorted(pair)} 同时存在于本轮承诺范围",
                        classes=tuple(sorted(pair)),
                    )
                )

        need = ctx.pick - len(ctx.reserved)
        if need > len(free):
            conflicts.append(
                Conflict(
                    kind="slot_capacity",
                    detail=f"还需 {need} 个槽，空闲槽仅 {len(free)} 个",
                    slots=tuple(sorted(free)),
                )
            )
        return conflicts


# --------------------------------------------------------------------------- #
# 大规模下界流（无互斥）
# --------------------------------------------------------------------------- #


class FlowSolver:
    """带类别席位下界的可行性流（参考实现，主路径使用紧凑匹配求解器）。

    网络：``S -> 类别汇聚(下界=类别欠席数, 上界=类数) -> 类(容量1) ->
    候选(容量1) -> 槽(容量1) -> T``。下界挂在 S 侧的汇聚边上，做
    super-source/super-sink 变换；``T -> S`` 回流边把问题变成可行循环流，
    其承载流量即 S->T 的实际选用量。
    """

    def __init__(self, ctx: FeasibilityContext):
        self.ctx = ctx
        self._build()

    def _build(self) -> None:
        ctx = self.ctx
        reserved_classes = {s.cls for s in ctx.reserved}
        free = list(ctx.free_slots)
        self.free = free
        slot_index = {s: i for i, s in enumerate(free)}
        self.slot_index = slot_index

        pool = [
            c
            for c in ctx.catalog.eligible()
            if c.cls not in reserved_classes and (c.slots & set(free))
        ]
        self.pool = pool
        classes = sorted({c.cls for c in pool})
        self.classes = classes
        cls_pos = {cl: i for i, cl in enumerate(classes)}
        self.cls_pos = cls_pos

        cat_of: Dict[str, List[int]] = defaultdict(list)
        for i, cl in enumerate(classes):
            rep = next(c for c in pool if c.cls == cl)
            cat_of[rep.category].append(i)
        reserved_cat: Dict[str, int] = defaultdict(int)
        for s in ctx.reserved:
            reserved_cat[s.category] += 1
        # 汇聚节点必须覆盖全部公布类别（含池内已无候选的欠席类别），
        # 否则其下界边缺失，不可行会被误判可行。
        cat_names = sorted(set(cat_of) | set(ctx.category_min) | set(reserved_cat))

        # 节点：S=0, T=1, 类别汇聚, 类, 候选, 槽, SS, TT
        ncls, ncand, nslot = len(classes), len(pool), len(free)
        base_cat = 2
        base_cls = base_cat + len(cat_names)
        base_cand = base_cls + ncls
        base_slot = base_cand + ncand
        SS = base_slot + nslot
        TT = SS + 1
        n = TT + 1
        self.S, self.T, self.SS, self.TT = 0, 1, SS, TT
        self.cand_node = {c.cid: base_cand + j for j, c in enumerate(pool)}

        dinic = _Dinic(n)
        demand = [0] * n
        self.cat_lower: Dict[str, int] = {}

        for k, cat in enumerate(cat_names):
            cat_node = base_cat + k
            minimum = max(0, ctx.category_min.get(cat, 0) - reserved_cat.get(cat, 0))
            upper = len(cat_of[cat])
            if minimum > upper:
                # 欠席数超过该类别可选类数，下界不可满足，直接标记无解。
                self._solved = True
                self._feasible = False
                self.total_demand = -1
                self.dinic = dinic
                self._flow_value = 0
                self._selectable = set()
                return
            # S -> 类别汇聚，容量 [minimum, upper]。
            dinic.add_edge(0, cat_node, upper - minimum)
            demand[0] -= minimum
            demand[cat_node] += minimum
            if minimum:
                self.cat_lower[cat] = minimum
            for i in cat_of[cat]:
                dinic.add_edge(cat_node, base_cls + i, 1)

        for j, c in enumerate(pool):
            dinic.add_edge(base_cls + cls_pos[c.cls], base_cand + j, 1)
            for s in c.slots:
                if s in slot_index:
                    dinic.add_edge(base_cand + j, base_slot + slot_index[s], 1)
        self._slot_edges: List[Tuple[int, int]] = []
        for i in range(nslot):
            self._slot_edges.append(dinic.add_edge(base_slot + i, 1, 1))

        # 回流边：其承载流量即 S->T 选用量。
        self._ts_u, self._ts_idx = dinic.add_edge(1, 0, 10**9)
        total_demand = 0
        for v, d in enumerate(demand):
            if d > 0:
                dinic.add_edge(SS, v, d)
                total_demand += d
            elif d < 0:
                dinic.add_edge(v, TT, -d)
        self.dinic = dinic
        self.total_demand = total_demand
        self._solved = False
        self._feasible = False
        self._flow_value = 0
        self._selectable: Optional[Set[str]] = None

    def _solve(self) -> None:
        if self._solved:
            return
        self._solved = True
        ctx = self.ctx
        need = ctx.pick - len(ctx.reserved)
        reserved_cat: Dict[str, int] = defaultdict(int)
        for s in ctx.reserved:
            reserved_cat[s.category] += 1
        all_cats = set(ctx.category_min) | set(reserved_cat)
        deficit_total = sum(
            max(0, ctx.category_min.get(cat, 0) - reserved_cat.get(cat, 0))
            for cat in all_cats
        )
        if need < 0 or len(self.free) < need or deficit_total > need:
            self._feasible = False
            return
        f = self.dinic.max_flow(self.SS, self.TT)
        if f != self.total_demand:
            self._feasible = False
            return
        # 切断 SS/TT 子系统（把关联边容量置零，保持边表索引不失效），
        # 防止后续 S->T 增广借道 SS/TT 回退已经成立的循环流。
        for v in range(self.dinic.n):
            for edge in self.dinic.graph[v]:
                if edge[0] in (self.SS, self.TT) or v in (self.SS, self.TT):
                    edge[2] = 0
        self.dinic.max_flow(self.S, self.T)
        # 真实入选量 = 各 槽->T 边的占用（即其反向边容量），不受循环流
        # 回流边读数失真影响。
        used = 0
        for u, idx in self._slot_edges:
            rev_idx = self.dinic.graph[u][idx][1]
            to = self.dinic.graph[u][idx][0]
            used += self.dinic.graph[to][rev_idx][2]
        self._flow_value = used
        self._feasible = used >= need
        if self._feasible:
            self._compute_selectable()

    def _compute_selectable(self) -> None:
        """残量网络上同时「S 可达」且「可达 T」的候选可进入某个最大流。"""
        fwd = self.dinic.reachable(self.S)
        can_t = self.dinic.can_reach(self.T)
        selectable: Set[str] = set()
        for cid, node in self.cand_node.items():
            if node in fwd and node in can_t:
                selectable.add(cid)
        self._selectable = selectable

    @property
    def feasible(self) -> bool:
        self._solve()
        return self._feasible

    def selectable_ids(self) -> Set[str]:
        self._solve()
        return set(self._selectable or ())

    def force_candidate(self, c: Candidate, slot: str) -> bool:
        """把 c 强制占 slot 后，剩余轮次是否仍可完成。"""
        ctx = self.ctx
        if slot not in c.slots or slot in ctx.occupied:
            return False
        forced = Selection(
            cid=c.cid, cls=c.cls, category=c.category, slot=slot,
            score=float(ctx.catalog.score(c)), representative=True,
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
        return FlowSolver(sub).feasible


def make_solver(ctx: FeasibilityContext):
    if ctx.mutual_exclusion:
        return BacktrackingSolver(ctx)
    # 无互斥路径统一使用有界内存的紧凑匹配求解器；FlowSolver 保留为
    # 参考实现与测试交叉验证用途。
    from .compact import CompactMatchingSolver, reach_bits_from_catalog

    reach, class_category = reach_bits_from_catalog(ctx, ctx.catalog)
    return CompactMatchingSolver(ctx, reach, class_category)


def is_completable(ctx: FeasibilityContext, pool: Sequence[Candidate]) -> bool:
    if ctx.mutual_exclusion:
        return BacktrackingSolver(ctx).solve(pool) is not None
    return make_solver(ctx).feasible


def explain_infeasible(ctx: FeasibilityContext, pool: Sequence[Candidate]) -> List[Conflict]:
    return BacktrackingSolver(ctx).explain(pool)
