# 衍射候选、批段与仪器时段交换资料

资料是本地合成数据。交换记录见 `samples/request.json`。同名张量存为独立的 NumPy 文件，允许在有限工作区内按需内存映射读取。坐标、版本和操作用语见 [交换约定](exchange.md)。

使用 Python 3.11。安装固定版本依赖后，可以列出资料、执行输入一致性检查，以及运行选样系统的全部测试。

```sh
python3 -m pip install -r requirements.txt
python3 inspect_materials.py
PYTHONPATH=. python3 -I -m unittest discover -s tests -v
PYTHONPATH=. python3 -I run_exchange.py
```

资料清单会显示张量形状、类型和字节数。检查只读取合成资料，不会修改交换文件。
`-I` 隔离模式下当前目录不在 `sys.path`，因此用 `PYTHONPATH=.` 显式声明；测试模块自身也会把仓库根加入路径。

## 选样系统（`diffraction/`）

| 模块 | 职责 |
| --- | --- |
| `ingest.py` | 分块合并、同轮身份去重、修订识别、fp16→fp64 稳定精度视图、权威次序 |
| `workspace.py` | 受限工作区字节预算记账，超额转 `WORKSPACE_LIMITED` |
| `feasibility.py` | 含互斥的回溯求解器，以及带类别下界的参考最大流（Dinic） |
| `compact.py` | 有界内存的位图+Kuhn 紧凑匹配求解器（规模路径主用） |
| `ranking.py` | 类代表、可完成性、TopK 贪心入槽、剩余容量视图 |
| `sampling.py` | 温度 Softmax、PCG64、按 ID 升序的左闭右开累积区间、无放回抽样 |
| `engine.py` | 预览/外部占用/确认状态机与版本协议 |
| `pipeline.py` | 外存分数按块流读、紧凑前沿、不展开候选×槽笛卡尔积 |
| `audit.py` | 追加式 JSONL 审计：槽绑定与抽样支持域回看 |

关键口径：

* 每对称类至多一个代表；类代表是「仍能进入某个合法完整集合的该类最高分成员」，
  领导者放不进任何可承诺槽时报告替代代表（`blocked_leaders`）。
* 排名按 fp64 分数降序、同分候选 ID 自然序升序；候选块重排、重复传输不改变
  权威次序、排名或抽样序列。
* 未齐批次只能预览不能预留；预览仅在候选版本与槽位版本一致时可兑现；
  外部占用使旧预览失效时返回受影响冲突与剩余容量，已确认预留不撤回。
* 未确认计划区分 `incomplete` / `infeasible` / `workspace_limited` 三种状态。
* 规模路径用每候选一个槽位位图整数（32 槽用 uint32）替代候选×槽矩阵，
  活动分数区与前沿均按字节预算记账；预算不足只返回 `workspace_limited`，
  不给不可靠结论。

## 输出（`outputs/`）

`run_exchange.py` 重放 `request.json` 的事件并运行规模流水线，写入：

* `season_report.json` —— 各预览/确认的状态、选择、冲突、剩余容量与代表；
* `scale_report.json` —— 规模 TopK/抽样结果、工作区峰值与抽样轨迹；
* `*_audit.jsonl` —— 追加式审计，可按槽查绑定、按请求查抽样时的备选支持域。
