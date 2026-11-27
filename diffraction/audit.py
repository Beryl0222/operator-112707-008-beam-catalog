"""追加式审计：机时一旦交给后续实验即可回看绑定细节。

审计只追加、不改写，记录三类事实：

* 成功预留（含 TopK 与抽样两种来源）及其绑定槽、当时分数；
* 每次抽样的支持域、64 位概率、PCG64 均匀值与累积区间；
* 外部占用与预览/确认的版本对应关系。

存储为 JSON Lines，写入目录与不可信输入目录分离。
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


def _json_default(obj: Any):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"不可序列化对象 {type(obj)!r}")


class AuditJournal:
    """内存账本 + 可选 JSONL 落盘的追加审计。"""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self.records: List[Dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Dict[str, Any]) -> None:
        record = dict(record)
        record["seq"] = len(self.records)
        self.records.append(record)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=_json_default))
                fh.write("\n")

    def reservations(self) -> List[Dict[str, Any]]:
        return [r for r in self.records if r["fact"] == "reservation"]

    def slot_binding(self, slot: str) -> Optional[Dict[str, Any]]:
        """查当时绑定到某槽的候选（含来源与轮次版本）。"""
        for r in self.records:
            if r["fact"] == "reservation" and r["slot"] == slot:
                return r
        return None

    def sampling_support(self, request_id: str) -> List[Dict[str, Any]]:
        """查某次抽样每一步还剩哪些选择。"""
        return [
            r
            for r in self.records
            if r["fact"] == "sampling_step" and r["request_id"] == request_id
        ]

    def external_occupations(self) -> List[Dict[str, Any]]:
        return [r for r in self.records if r["fact"] == "external_occupation"]
