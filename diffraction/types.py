"""候选、轮次与结果的核心数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, List, Optional, Tuple


def natural_id_key(cid: str):
    """候选 ID 的稳定排序键：数字按数值、其余按字符串逐段比较。

    小资料 ID 为单字母（a, b, ...），规模资料为 ``"0".."32767"``。
    纯字符串排序会把规模 ID 排成字典序（"10" < "2"），因此用
    「数字段转 int、非数字段保持字符串」的自然序，同轮内全局一致，
    与候选块的到达顺序无关。
    """
    parts = []
    token = []
    is_digit = cid[:1].isdigit()
    for ch in cid:
        if ch.isdigit() == is_digit:
            token.append(ch)
        else:
            parts.append((0, int("".join(token))) if is_digit else (1, "".join(token)))
            token = [ch]
            is_digit = ch.isdigit()
    if token:
        parts.append((0, int("".join(token))) if is_digit else (1, "".join(token)))
    return tuple(parts)


@dataclass(frozen=True)
class Candidate:
    """一行候选（身份与支持关系，分数不在结构内常驻）。

    分数只在权威输入上按需复算，避免每行结构长期携带半精度数组。
    """

    cid: str
    cls: str
    category: str
    slots: FrozenSet[str]
    valid: bool
    index: int
    """该候选在轮次权威候选次序中的下标，即规模资料的分数下标。"""

    def key(self):
        return natural_id_key(self.cid)


class PlanState(str, Enum):
    """未确认计划的三种可解释状态，外加正常状态。"""

    OK = "ok"
    INCOMPLETE = "incomplete"
    """轮声明的块尚未全部收齐，预览仅供参考、不能预留。"""
    INFEASIBLE = "infeasible"
    """候选已齐，但当前容量/席位/互斥下不存在合法完整集合。"""
    WORKSPACE_LIMITED = "workspace_limited"
    """需要更多工作区才能继续判断，当前不能给出可靠结论。"""


@dataclass(frozen=True)
class Conflict:
    """一条可解释的冲突/阻塞说明。"""

    kind: str
    """blocked_candidate / category_min / mutual_exclusion / slot_capacity /
    reservation / workspace / incomplete。"""
    detail: str
    cids: Tuple[str, ...] = ()
    slots: Tuple[str, ...] = ()
    classes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Selection:
    """一条成功入槽的选择（或已预留承诺）。"""

    cid: str
    cls: str
    category: str
    slot: str
    score: float
    representative: bool
    """入槽时是否为该类的当前最高分可完成代表。"""


@dataclass
class RoundSpec:
    """一轮实验的公布参数。"""

    slots: Tuple[str, ...]
    category_min: dict
    pick: int
    temperature: float
    seed: int
    mutual_exclusion: Tuple[FrozenSet[str], ...] = ()
    batches: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.pick <= 0:
            raise ValueError("pick 必须为正")
        if not (self.temperature > 0.0) or self.temperature in (float("inf"),):
            raise ValueError("温度必须是有限正浮点数")
        # 统一成 frozenset 元组，顺序固定以便复现。
        self.mutual_exclusion = tuple(
            sorted((frozenset(pair) for pair in self.mutual_exclusion), key=lambda s: sorted(s))
        )
        if any(len(pair) != 2 for pair in self.mutual_exclusion):
            raise ValueError("mutual_exclusion 只支持成对类名")
        self.slots = tuple(self.slots)
        self.batches = tuple(self.batches)


@dataclass
class PreviewResult:
    """一次预览或确认尝试的完整业务结果。"""

    request_id: Optional[str]
    state: PlanState
    selections: List[Selection] = field(default_factory=list)
    conflicts: List[Conflict] = field(default_factory=list)
    remaining_capacity: dict = field(default_factory=dict)
    """当前仍空闲的槽 -> 与它兼容的剩余候选 ID 列表。"""
    class_representatives: dict = field(default_factory=dict)
    """类 -> 本次采用的代表候选 ID（最高分可完成者，可能不是类内最高分）。"""
    blocked_leaders: List[dict] = field(default_factory=list)
    """类内最高分代表放不进任何可承诺槽时的说明及替代代表。"""
    candidate_version: Optional[str] = None
    slot_version: Optional[str] = None
    missing_batches: Tuple[str, ...] = ()
    sampling_trace: Optional[dict] = None
    """探索抽样时的逐步概率、随机数与备选支持域记录。"""
    limit: int = 0
