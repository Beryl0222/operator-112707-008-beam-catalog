"""受限工作区：统计活动张量/缓冲占用的字节数。

约定（见 exchange.md「规模 profile」）：预算约束活动分数区、索引及
可完成性判定的临时张量，而不是约束只读内存映射本身。所有工作缓冲在
分配前向 ``Workspace`` 申请，超额时抛出 :class:`WorkspaceLimit`，由上层
转成「给更多工作区才能继续判断」的计划状态。
"""

from __future__ import annotations


class WorkspaceLimit(RuntimeError):
    """当前字节预算不足以容纳本次活动缓冲。"""

    def __init__(self, need: int, budget: int, purpose: str):
        super().__init__(f"工作区不足：{purpose} 需要 {need} 字节，预算 {budget}")
        self.need = need
        self.budget = budget
        self.purpose = purpose


class Workspace:
    """按字节跟踪当前所有活动工作缓冲的占用。

    嵌套作用域用上下文管理器自动归还；同一份逻辑数据只登记一次，避免
    别名重复计数。
    """

    def __init__(self, budget: int):
        if budget <= 0:
            raise ValueError("budget 必须为正整数")
        self.budget = int(budget)
        self.used = 0
        self.peak = 0

    def acquire(self, nbytes: int, purpose: str = "buffer") -> int:
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("nbytes 不能为负")
        if self.used + nbytes > self.budget:
            raise WorkspaceLimit(nbytes, self.budget - self.used, purpose)
        self.used += nbytes
        self.peak = max(self.peak, self.used)
        return self.used

    def release(self, nbytes: int) -> None:
        nbytes = int(nbytes)
        if nbytes > self.used:
            raise AssertionError("归还量超过已登记工作区")
        self.used -= nbytes

    class Scope:
        def __init__(self, ws: "Workspace", nbytes: int, purpose: str):
            self._ws = ws
            self._nbytes = nbytes
            self._purpose = purpose

        def __enter__(self):
            self._ws.acquire(self._nbytes, self._purpose)
            return self

        def __exit__(self, exc_type, exc, tb):
            self._ws.release(self._nbytes)
            return False

    def scope(self, nbytes: int, purpose: str = "buffer") -> "Workspace.Scope":
        return Workspace.Scope(self, nbytes, purpose)
