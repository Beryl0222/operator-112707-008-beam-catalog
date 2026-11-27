"""分块到达、同轮身份合并、修订识别与权威输入复算。

关键口径（exchange.md）：

* 候选行由 ID、对称类、测量类别、支持时段集标识；score 张量按候选
  次序（即候选下标）给出。
* 无效行即使分数最高也不能取用，有效行必须是有限数。
* 传输重复以相同 ID 和输入内容识别；内容冲突只有标为修订的版本才能
  替换；轮声明的块全部收到之前不能预留，只能预览。
* 候选块重排、重复传输都不应改变排名或抽样序列——权威次序由输入
  候选下标唯一确定，与到达顺序无关。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import Candidate


def _row_fingerprint(row: Sequence) -> bytes:
    """单行输入内容的稳定指纹（不含分数，分数由独立权威张量承载）。"""
    cid, cls, category, slots, valid = row[:5]
    payload = (cid, cls, category, tuple(slots), bool(valid))
    return repr(payload).encode("utf-8")


class ChunkConflict(ValueError):
    """同批次再次到达但内容不同，且未声明为修订。"""


@dataclass
class ChunkState:
    batch_id: str
    fingerprint: bytes
    rows: Tuple[tuple, ...]
    revised: bool = False


class ChunkAssembler:
    """按轮次身份合并分段到达的候选块。"""

    def __init__(self, declared_batches: Iterable[str]):
        self.declared = tuple(declared_batches)
        self._chunks: Dict[str, ChunkState] = {}
        self.conflicts: List[str] = []

    @property
    def received(self) -> Tuple[str, ...]:
        return tuple(b for b in self.declared if b in self._chunks)

    @property
    def missing(self) -> Tuple[str, ...]:
        return tuple(b for b in self.declared if b not in self._chunks)

    @property
    def complete(self) -> bool:
        return not self.missing

    def add_chunk(self, batch_id: str, rows: Sequence[tuple], revised: bool = False) -> bool:
        """合并一个候选块。

        返回 ``True`` 表示本次确实改变了权威内容；完全重复的重传返回
        ``False``。同 ID 批次内容变化且 ``revised=False`` 时抛出
        :class:`ChunkConflict`，旧内容保持有效。
        """
        if batch_id not in self.declared:
            raise KeyError(f"未声明的批次 {batch_id!r}")
        rows = tuple(tuple(r) for r in rows)
        fp = hashlib.sha256(b"|".join(_row_fingerprint(r) for r in rows)).digest()
        old = self._chunks.get(batch_id)
        if old is not None:
            if old.fingerprint == fp:
                return False  # 相同 ID + 相同内容：幂等重传，忽略
            if not revised:
                self.conflicts.append(batch_id)
                raise ChunkConflict(
                    f"批次 {batch_id} 内容冲突：未声明修订，保留已收版本"
                )
        self._chunks[batch_id] = ChunkState(batch_id, fp, rows, revised)
        return True

    def ordered_rows(self) -> List[tuple]:
        """按权威候选下标输出全部行。

        输入行携带原始下标（规模资料即分数下标）；组装时按下标排序，
        因此块的到达/重排顺序不影响权威次序。
        """
        indexed: List[Tuple[int, tuple]] = []
        for state in self._chunks.values():
            for row in state.rows:
                # 约定最后一个可选位置为原始下标；小资料由调用方显式给出。
                indexed.append((row[5] if len(row) > 5 else len(indexed), row[:5]))
        indexed.sort(key=lambda pair: pair[0])
        return [row for _, row in indexed]

    def candidate_version(self) -> str:
        h = hashlib.sha256()
        for batch_id in self.declared:
            state = self._chunks.get(batch_id)
            h.update(batch_id.encode())
            h.update(state.fingerprint if state else b"<missing>")
        return h.hexdigest()[:16]


class ScoreView:
    """半精度分数张量的只读稳定精度视图。

    所有比较、归一化都在 fp64 下进行：fp16 -> fp64 为精确转换，既消除
    半精度比较的不稳定，也保证 Softmax 概率以 64 位参考口径计算。
    底层数组保持内存映射，不在内存中展开全量副本。
    """

    def __init__(self, raw: np.ndarray):
        if raw.ndim != 1:
            raise ValueError("score 张量必须是一维")
        self._raw = raw

    def score64(self, index: int) -> np.float64:
        return np.float64(self._raw[index])

    def is_finite(self, index: int) -> bool:
        return bool(np.isfinite(self._raw[index]))

    def raw_dtype(self) -> np.dtype:
        return self._raw.dtype


class CandidateCatalog:
    """权威候选表：身份信息 + 有效性判定，分数仍按需从 ScoreView 取。"""

    def __init__(self, rows: Sequence[tuple], scores: ScoreView):
        self._by_id: Dict[str, Candidate] = {}
        ordered: List[Candidate] = []
        for index, row in enumerate(rows):
            cid, cls, category, slot_list, valid = row
            cand = Candidate(
                cid=str(cid),
                cls=str(cls),
                category=str(category),
                slots=frozenset(str(s) for s in slot_list),
                valid=bool(valid) and scores.is_finite(index),
                index=index,
            )
            if cid in self._by_id:
                raise ValueError(f"候选 ID 重复：{cid}")
            self._by_id[cand.cid] = cand
            ordered.append(cand)
        self.ordered = tuple(ordered)
        self.scores = scores

    def get(self, cid: str) -> Candidate:
        return self._by_id[cid]

    def eligible(self) -> List[Candidate]:
        """有效且分数有限、且至少声明了一个支持槽的候选。"""
        return [c for c in self.ordered if c.valid and c.slots]

    def score(self, c: Candidate) -> np.float64:
        return self.scores.score64(c.index)


def slot_version(available_slots: Iterable[str]) -> str:
    """当前明确可用槽列表的版本指纹。"""
    h = hashlib.sha256("\x1f".join(sorted(available_slots)).encode("utf-8"))
    return h.hexdigest()[:16]


def build_scale_candidate(index: int, scale_cfg: dict, slot_names: Sequence[str]) -> tuple:
    """按规模 profile 口径从分数下标生成一行候选（不含分数）。

    类为 i 对 class_mod 取余，类别为类号对 category_mod 取余，每个
    偏移值加到 i 后对 slots 取余产生支持槽。
    """
    n_slots = int(scale_cfg["slots"])
    cls = index % int(scale_cfg["class_mod"])
    category = cls % int(scale_cfg["category_mod"])
    support = tuple(
        slot_names[(index + offset) % n_slots]
        for offset in scale_cfg["candidate_slot_offsets"]
    )
    return (str(index), str(cls), str(category), support, True, index)
