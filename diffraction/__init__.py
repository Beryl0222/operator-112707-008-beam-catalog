"""衍射机时候选选样系统。

模块划分：

* ``types``      —— 候选、轮次配置与结果数据结构
* ``workspace``  —— 受限工作区（字节预算）统计
* ``ingest``     —— 分块到达、同轮合并、修订与权威输入复算
* ``feasibility``—— 可完成性判定（小规模回溯 / 大规模下界流）
* ``ranking``    —— 稳定精度排名、类代表与 TopK 贪心入槽
* ``sampling``   —— 温度 Softmax、PCG64、无放回探索抽样
* ``engine``     —— 预览 / 外部占用 / 确认协议与状态机
* ``audit``      —— 机时绑定与抽样选择的追加式审计
* ``pipeline``   —— 受限内存的规模（外存分数）流水线
"""

from .types import Candidate, RoundSpec, Selection, PreviewResult, Conflict
from .engine import SelectionEngine
from .pipeline import ScalePipeline

__all__ = [
    "Candidate",
    "RoundSpec",
    "Selection",
    "PreviewResult",
    "Conflict",
    "SelectionEngine",
    "ScalePipeline",
]
