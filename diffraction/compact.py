"""有界内存的紧凑匹配求解器（规模资料、无互斥路径）。

动机：规模轮有 307 个类、32 个槽，但只需选 12 个候选。完整候选×槽流图
的边表会超出工作区字节预算，而类→槽的可达关系本身只有
``307 × 32 bit``。本求解器：

* 用每位一个槽的整数位图保存类可达槽，匹配数组规模仅 O(类+槽)；
* 类别席位下限通过「普通 Kuhn 最大匹配 + 欠席类别优先的有限重排重试」
  强制：最大匹配给出可达到的最大入选类数，重排只改变类的增广顺序，
  存在满足下限的匹配时必然存在一个让欠席类别先占槽的顺序；
* 候选级「能否进入某个合法完整集合」通过锁定 类→槽 边后重跑匹配判定，
  全程不建候选×槽矩阵，临时缓冲向工作区记账。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

from .types import Candidate


@dataclass
class CompactMatchingSolver:
    ctx: "object"
    reach_bits: Dict[str, int]
    """类 -> 槽位掩码（槽位按 ctx.slots 下标置位，已按空闲槽过滤）。"""
    class_category: Dict[str, str]

    def __post_init__(self):
        self.free_list = list(self.ctx.free_slots)
        self.slot_pos = {s: i for i, s in enumerate(self.ctx.slots)}
        self.free_mask = 0
        for s in self.ctx.free_slots:
            self.free_mask |= 1 << self.slot_pos[s]
        reserved_classes = {s.cls for s in self.ctx.reserved}
        self.classes = sorted(c for c in self.reach_bits if c not in reserved_classes)
        self.mask = {c: self.reach_bits[c] & self.free_mask for c in self.classes}
        reserved_cat: Dict[str, int] = {}
        for s in self.ctx.reserved:
            reserved_cat[s.category] = reserved_cat.get(s.category, 0) + 1
        self.cat_deficit = {
            cat: max(0, self.ctx.category_min.get(cat, 0) - reserved_cat.get(cat, 0))
            for cat in sorted(set(self.ctx.category_min) | set(reserved_cat))
        }
        self.need = self.ctx.pick - len(self.ctx.reserved)
        self._deficit_total = sum(self.cat_deficit.values())
        self._feasible: Optional[bool] = None
        self._selectable_classes: Optional[Set[str]] = None

    # ------------------------------------------------------------------ #
    def _kuhn_match(
        self,
        order,
        force: Optional[Tuple[str, int]] = None,
    ) -> Optional[Dict[int, str]]:
        """配额感知的 Kuhn 匹配。

        普通增广可能把一个欠席类别挤出匹配；每次成功增广后校验类别计数，
        若某欠席类别被挤出，则对该类别中尚未匹配的类立即再做增广，失败
        则回滚本次增广。回滚保证先前满足的下限不被破坏。
        """
        match_slot: Dict[int, str] = {}
        match_class: Dict[str, str] = {}
        masks = dict(self.mask)
        cat_count: Dict[str, int] = {cat: 0 for cat in self.cat_deficit}
        need = self.need
        deficits = dict(self.cat_deficit)

        if force is not None:
            cls, bit_pos = force
            if cls not in self.mask or not (self.mask[cls] & (1 << bit_pos)):
                return None
            match_slot[bit_pos] = cls
            match_class[cls] = bit_pos
            locked = 1 << bit_pos
            for other in masks:
                masks[other] &= ~locked
            cat = self.class_category.get(cls)
            if cat in cat_count:
                cat_count[cat] += 1
                if deficits[cat] > 0:
                    deficits[cat] -= 1
            need -= 1
            if sum(deficits.values()) > need:
                return None

        def dfs(start: str, seen: Set[int]) -> bool:
            bits = masks.get(start, 0)
            while bits:
                low = bits & -bits
                bit_pos = low.bit_length() - 1
                bits ^= low
                if bit_pos in seen:
                    continue
                seen.add(bit_pos)
                owner = match_slot.get(bit_pos)
                if owner is None or dfs(owner, seen):
                    match_slot[bit_pos] = start
                    match_class[start] = bit_pos
                    return True
            return False

        def augment(cls: str) -> bool:
            return dfs(cls, set())

        for cls in order:
            if cls in match_class or len(match_slot) >= self.need:
                continue
            before_slot = dict(match_slot)
            before_class = dict(match_class)
            before_cat = dict(cat_count)
            if not augment(cls):
                continue
            # 重算类别计数（增广路可能重指了若干类）。
            cat_count = {cat: 0 for cat in self.cat_deficit}
            for matched_cls in match_slot.values():
                cat = self.class_category.get(matched_cls)
                if cat in cat_count:
                    cat_count[cat] += 1
            if not all(cat_count.get(cat, 0) >= d for cat, d in self.cat_deficit.items()):
                # 尝试把每个欠席类别中未匹配的类补进来。
                repaired = True
                for cat, deficit in self.cat_deficit.items():
                    while cat_count.get(cat, 0) < deficit:
                        candidates = [
                            c for c in self.classes
                            if self.class_category.get(c) == cat and c not in match_class
                        ]
                        if not candidates or not any(augment(c) for c in candidates):
                            repaired = False
                            break
                        cat_count[cat] += 1
                if not repaired:
                    match_slot.clear(); match_slot.update(before_slot)
                    match_class.clear(); match_class.update(before_class)
                    cat_count = before_cat

        if len(match_slot) < self.need or not all(
            cat_count.get(cat, 0) >= d for cat, d in self.cat_deficit.items()
        ):
            return None
        return match_slot

    def _orders(self):
        """生成有限个类顺序：自然序 + 每个欠席类别优先的轮转序。"""
        base = list(self.classes)
        yield tuple(base)
        for cat in sorted(self.cat_deficit):
            if self.cat_deficit[cat] <= 0:
                continue
            front = [c for c in base if self.class_category.get(c) == cat]
            rest = [c for c in base if self.class_category.get(c) != cat]
            yield tuple(front + rest)

    def _find_match(self, force=None) -> Optional[Dict[int, str]]:
        for order in self._orders():
            found = self._kuhn_match(order, force=force)
            if found is not None:
                return found
        return None

    @property
    def feasible(self) -> bool:
        if self._feasible is None:
            if (
                self.need < 0
                or len(self.free_list) < self.need
                or self._deficit_total > self.need
            ):
                self._feasible = False
            else:
                self._feasible = self._find_match() is not None
        return self._feasible

    def selectable_classes(self) -> Set[str]:
        """能出现在某个合法完整匹配中的类（锁定其某条支持边仍可成套）。"""
        if self._selectable_classes is not None:
            return set(self._selectable_classes)
        result: Set[str] = set()
        if not self.feasible:
            self._selectable_classes = result
            return result
        for cls in self.classes:
            bits = self.mask[cls]
            while bits:
                low = bits & -bits
                bit_pos = low.bit_length() - 1
                bits ^= low
                if self._find_match(force=(cls, bit_pos)) is not None:
                    result.add(cls)
                    break
        self._selectable_classes = result
        return set(result)

    def candidate_can_complete(self, cand: Candidate) -> bool:
        """候选 cand 绑定其任一支持槽后仍可成套。"""
        if not self.feasible:
            return False
        for s in self.ctx.slots:
            if s not in cand.slots or s not in self.slot_pos:
                continue
            bit_pos = self.slot_pos[s]
            if not (self.mask.get(cand.cls, 0) & (1 << bit_pos)):
                continue
            if self._find_match(force=(cand.cls, bit_pos)) is not None:
                return True
        return False

    def force_candidate(self, cand: Candidate, slot: str) -> bool:
        bit_pos = self.slot_pos.get(slot)
        if bit_pos is None or slot not in cand.slots:
            return False
        return self._find_match(force=(cand.cls, bit_pos)) is not None


def reach_bits_from_catalog(ctx, catalog) -> Tuple[Dict[str, int], Dict[str, str]]:
    """从候选目录汇总类可达槽位图与类->类别映射。"""
    slot_pos = {s: i for i, s in enumerate(ctx.slots)}
    reach: Dict[str, int] = {}
    class_category: Dict[str, str] = {}
    reserved_classes = {s.cls for s in ctx.reserved}
    for c in catalog.eligible():
        if c.cls in reserved_classes:
            continue
        bits = 0
        for s in c.slots:
            if s in ctx.free_slots:
                bits |= 1 << slot_pos[s]
        reach[c.cls] = reach.get(c.cls, 0) | bits
        class_category[c.cls] = c.category
    return reach, class_category
