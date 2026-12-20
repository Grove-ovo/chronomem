# ChronoMem

[![CI](https://github.com/Grove-ovo/chronomem/actions/workflows/ci.yml/badge.svg)](https://github.com/Grove-ovo/chronomem/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Grove-ovo/chronomem/blob/main/LICENSE)

**给 AI Agent 的长期记忆引擎。** 每条记忆都带版本和生效区间，Agent 因此分得清三件事：
现在什么是真的、过去什么是真的、哪些记忆不该再用。

ChronoMem 是一个零第三方依赖的 Python 库，数据保存在单个 SQLite 文件里。

## 它解决什么问题

会话跨越几十轮之后，扁平的记忆库会出现三类失真：

| 失真 | 表现 |
|---|---|
| 新旧并存 | 改过的设置，新旧两条记录一起被召回，Agent 按过期的那条行动 |
| 局部修改丢细节 | “只改超时时间，其余不变”之后，未提到的字段丢失 |
| 代码变了记忆没变 | 记忆绑定的函数已被重构或删除，记忆库照旧把它交给 Agent |

## 三个保证

| 保证 | 含义 | 靠什么保证 |
|---|---|---|
| 单一现行 | 同一个 `(namespace, entity, slot)` 至多一条现行记忆 | 数据库的部分唯一索引，绕过本库直接写 SQL 也违反不了 |
| 零过期泄露 | 当前态检索只返回现行记忆 | 检索时的硬性过滤；已撤销或已漂移的槽位以 notice 提示拒答 |
| 可回溯 | 每个版本都保留生效区间，时间旅行能还原任意历史轮次 | 多版本存储；时间不能倒退，同一键的生效区间不重叠 |

## 现在做到哪一步

当前版本（v0.2）是**可信内核**：可以在代码里嵌入的库，加上一个命令行工具。

还没有做的，按计划顺序：

- **v0.3 Agent 接入**：MCP server、检索命中时惰性校验锚点、槽位对齐。
- **v0.4 会自己记**：从对话里自动抽取记忆。
- **v0.5 记得准**：语义与向量检索。
- **v0.6 可治理**：删除、授权、审计、服务模式。

完整的需求与验收标准见 [PRD v2.0](https://github.com/Grove-ovo/chronomem/blob/main/docs/requirements/ChronoMem_PRD_v2.0.md)。

## 安装

需要 Python 3.11 或更高版本，其 SQLite 要带 FTS5 扩展（官方构建自带）。

```bash
pip install -e ".[dev]"
```

运行和测试都只需要标准库。`[dev]` 带上测试与静态检查用的工具；`[eval]` 带上 `tiktoken`，
评测用它统计 token。

## 快速开始

命令行的数据默认写入当前目录的 `chronomem.db`。下面每一段输出都是实际运行的结果。

### 写入：四态消解

每次写入都会和该键的现行记忆比较，落到四种结果之一。

```bash
chronomem add --entity user --slot db --value '"MySQL"' --turn 1
chronomem add --entity user --slot plan --value '"pro"' --turn 2
chronomem add --entity svc --slot retry_config --value '{"timeout_s": 15, "retries": 3, "backoff_s": 1}' --turn 2
chronomem add --entity user --slot db --value '"PostgreSQL"' --turn 4
```

前三条是 `ADD`（该键还没有记忆），第四条是 `SUPERSEDE`（整体覆盖，旧版本转为 `stale`）。
新值只包含旧值的部分字段时，走 `MERGE_PARTIAL`，没提到的字段保留：

```bash
chronomem add --entity svc --slot retry_config --value '{"timeout_s": 30}' --turn 5
```

```text
[MERGE_PARTIAL] default/svc/retry_config atom #5 → merged snapshot: {"timeout_s": 30, "retries": 3, "backoff_s": 1}
invariant_violations: none
```

`--turn` 是这条记忆开始生效的轮次，由调用方给出。

```bash
chronomem retract --entity user --slot plan --turn 6
```

```text
[RETRACT] atom #2 → retracted at turn 6
invariant_violations: none
```

### 检索：只返回现行记忆

```bash
chronomem retrieve "user 的数据库是什么" --entity user --slot db
```

```text
  #4 [active] user/db = "PostgreSQL" (turn 4→∞, score 2.019, token_overlap,fts,entity_match,slot_match)
poisoning_ratio: 0.000
```

`--entity` 和 `--slot` 提高该键的排序权重，不是过滤条件。查询碰到一个已撤销的槽位时，
它不会出现在结果里，而是作为 notice 提示调用方拒答或重新核实：

```bash
chronomem retrieve "user plan pro"
```

```text
  #4 [active] user/db = "PostgreSQL" (turn 4→∞, score 0.533, token_overlap,fts)
  ⚠ notice [retracted] user/plan (atom #2) — 该槽位不可作答，应拒答/重新核实
poisoning_ratio: 0.000
```

槽位被撤销后又写入了新的记忆，它就重新可以作答，不再出现 notice。

### 时间旅行

还原某一轮的完整世界状态：

```bash
chronomem as-of 2
```

```text
  #3 svc/retry_config = {"timeout_s": 15, "retries": 3, "backoff_s": 1} (live at turn 2: 2→5)
  #1 user/db = "MySQL" (live at turn 2: 1→4)
  #2 user/plan = "pro" (live at turn 2: 2→6)
```

只看某个键：

```bash
chronomem as-of 2 --entity user --slot db
```

```text
  #1 user/db = "MySQL" (live at turn 2: 1→4)
```

生效区间是左闭右开的：`1→4` 表示第 1、2、3 轮有效，第 4 轮起由新版本接替。

### 时间不能倒退

新版本的生效轮次不能早于同一键上任何已有版本：

```bash
chronomem add --entity user --slot db --value '"Oracle"' --turn 3    # 退出码 4
```

```text
error: turn 3 is earlier than turn 4, at which the active version of 'default/user/db' became valid
```

这条命令以退出码 4 结束，库里没有写入任何内容。

### 代码锚点

记忆可以绑定到工作区里的一个文件，或文件里的一个 Python 符号。绑定时记下它的 SHA256 指纹，
之后可以检查它有没有变。先把下面这个文件准备出来：

```python
from pathlib import Path

Path("src").mkdir(exist_ok=True)
Path("src/payment.py").write_text(
    "class RefundService:\n"
    "    def process(self, amount):\n"
    "        return -amount\n",
    encoding="utf-8",
)
```

绑定并检查。锚点路径是相对工作区的，`--workspace` 指定工作区根目录：

```bash
chronomem add --entity svc --slot refund_entry --value '{"entry": "RefundService.process"}' --turn 7 --anchor "src/payment.py::RefundService.process" --workspace .
chronomem verify-anchors .
```

```text
  [OK     ] atom #6 ← src/payment.py::RefundService.process
invariant_violations: none
```

假设之后代码被重构，方法改了名：

```python
from pathlib import Path

Path("src/payment.py").write_text(
    "class RefundService:\n"
    "    def execute(self, amount):\n"
    "        return -amount\n",
    encoding="utf-8",
)
```

再检查一次，这条记忆被标为 `anchor_drifted`：

```bash
chronomem verify-anchors .
```

```text
  [DRIFTED] atom #6 ← src/payment.py::RefundService.process (symbol_missing)
invariant_violations: none
```

漂移的记忆不再作为检索结果返回：

```bash
chronomem retrieve "refund_entry" --entity svc --slot refund_entry
```

```text
no active records matched.
  ⚠ notice [anchor_drifted] svc/refund_entry (atom #6) — 该槽位不可作答，应拒答/重新核实
poisoning_ratio: 0.000
```

把改动撤销，再检查一次，会为这个键新建一条现行记忆，漂移的那个版本保持原样：

```python
from pathlib import Path

Path("src/payment.py").write_text(
    "class RefundService:\n"
    "    def process(self, amount):\n"
    "        return -amount\n",
    encoding="utf-8",
)
```

```bash
chronomem verify-anchors .
```

```text
  [OK     ] atom #7 ← src/payment.py::RefundService.process (anchor_restored)
invariant_violations: none
```

关于锚点，有三点需要知道：

- **`verify-anchors` 是一次显式扫描。`retrieve` 不会校验锚点。** 两次扫描之间，已经漂移的记忆
  仍会被检索到。检索命中时自动校验计划在 v0.3 实现。
- 读不了的文件（权限不足、源码有语法错误、源码超过约 8 MiB 因而不去解析）记为 `unknown`，记忆的状态保持不变。
  读错误不是漂移。
- 锚点必须解析到工作区内部。绝对路径、`..`、指向工作区外的符号链接都会在读取任何文件之前被拒绝；
  绑定时目标文件或符号必须已经存在。

### 检视版本链

```bash
chronomem inspect
```

```text
7 atoms across 4 version chains (invariant violations: none)

[default] svc · refund_entry
  #6    anchor_drifted t7→7    {"entry": "RefundService.process"}
  #7    active         t7→∞    {"entry": "RefundService.process"}

[default] svc · retry_config
  #3    stale          t2→5    {"timeout_s": 15, "retries": 3, "backoff_s": 1} superseded_by #5
  #5    active         t5→∞    {"timeout_s": 30, "retries": 3, "backoff_s": 1} supersedes #3

[default] user · db
  #1    stale          t1→4    "MySQL" superseded_by #4
  #4    active         t4→∞    "PostgreSQL" supersedes #1

[default] user · plan
  #2    retracted      t2→6    "pro"
```

每个命令在写入后都会检查不变量。加上 `--strict`，发现违例时以退出码 5 结束。

### 退出码

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 运行错误（例如数据库打不开） |
| 2 | 用法错误 |
| 3 | 什么都没做（例如要撤销的槽位没有现行记忆） |
| 4 | 请求被拒绝（时间倒退，或锚点不可用） |
| 5 | 发现不变量违例（仅在给出 `--strict` 时） |

```bash
chronomem retract --entity user --slot plan --turn 8    # 退出码 3
```

```text
[RETRACT] no active atom for default/user/plan — nothing to retract
```

`--db` 是全局选项，要放在子命令之前：

```bash
chronomem --db my.db inspect
```

## 在代码里使用

```python
from chronomem.resolver import ConflictResolver
from chronomem.retriever import Retriever
from chronomem.store import MemoryStore, TimeOrderError

store = MemoryStore("chronomem.db")  # 默认路径与命令行相同
resolver = ConflictResolver(store)
retriever = Retriever(store)

resolver.write("user", "lang", "Python", turn_id=9)
resolver.write("user", "lang", "Rust", turn_id=10)  # SUPERSEDE
try:
    resolver.write("user", "lang", "Go", turn_id=5)  # 早于现行版本的生效轮次
except TimeOrderError as error:
    print(error)

current = retriever.retrieve_current("user lang")
print(current.top.atom.value)                                     # Rust
print(retriever.retrieve_as_of(9, "user lang").top.atom.value)    # Python
store.close()
```

`MemoryStore` 可以在多个线程里共用。同一个数据库文件也可以被多个进程同时打开：
写入由 SQLite 串行化，遇到写锁会等待并重试；关闭时做检查点，数据库恢复成单个自包含的文件。

进程在写入中途被杀，不会留下半写的状态：已提交的写入都在，没提交的什么都没有。测试里用 `SIGKILL`
直接杀死写到一半的进程来验证这一点。断电时数据库同样不会损坏，但在默认的 `synchronous=NORMAL` 下，
最后几次提交可能丢失。

## 时间轴可视化

```bash
chronomem visualize --demo
chronomem --db chronomem.db visualize
```

```text
visualizer written: visualizer/index.html (9 atoms embedded)
```

生成的是自包含的 `visualizer/index.html`，不加载任何外部资源。每条版本链是一条时间轴，
版本段按状态着色（`active` 绿、`stale` 灰、`retracted` 红、`anchor_drifted` 橙），
可以按 namespace 过滤、按实体和值搜索、悬停查看详情。

## ChronoBench-100

随仓库附带一个确定性评测：100 组多会话冲突演化样本（5 类各 20 组）、160 条查询，
对比四套记忆系统。完整报告见 [reports/chronobench_results.md](https://github.com/Grove-ovo/chronomem/blob/main/reports/chronobench_results.md)。

| 系统 | Temporal_State_Acc ↑ | Stale_Poisoning_Rate ↓ | Slot_Merge_F1 ↑ | Abstention_Acc ↑ | As_Of_Acc ↑ | 平均上下文 Tokens/查询 ↓ |
|---|---|---|---|---|---|---|
| **ChronoMem** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **7** |
| Full-Context | 100.0% | 58.5% | 100.0% | 66.7% | 100.0% | 47 |
| Sliding Window | 100.0% | 56.4% | 91.4% | 66.7% | 0.0% | 43 |
| Naive Vector RAG | 10.0% | 58.6% | 36.3% | 0.0% | 50.0% | 76 |

### 评测方法与局限

- **四套系统都是规则系统**，全程没有调用语言模型。这个评测衡量的是记忆管理，不衡量模型能力。
- 对话的每一轮都附带结构化的 statement 元数据（实体、槽位、值、操作），对四套系统同等可见。
  所以它**不衡量**“从一段自然对话里抽取出记忆”的能力。
- 作答时直接使用查询给出的 `(entity, slot)`，也就是标准答案里的键，所以**不衡量**检索的质量。
  这些数字不是检索评测；去掉这个输入是 v0.3 的 ChronoBench v2（PRD FR-E01）。
- 样本由模板程序化生成，比真实对话简单、规整。结论只说明在这套合成数据上的差别，不能外推为
  生产环境的效果。
- Token 数用 `tiktoken` 的 `cl100k_base` 统计；没有安装 `tiktoken` 时报告会改用离线近似，并注明。
- ChronoMem 的 0.0% 污染率是结构性的：当前态检索只可能返回现行记忆。它是设计保证加测试确认，
  不是统计意义上的优势。
- 其余三套系统是为对照而写的简化实现，代表三类常见做法（全量上下文、近期窗口、向量检索），
  不是这些做法的最优形态。其中 Sliding Window 不调用模型做摘要，只保留最近 3 个会话的记录；
  Naive Vector RAG 用的是 TF-IDF 稀疏向量（词法），不是嵌入模型。

这些说明同样写在生成的报告里，报告单独流传时读者也能看到。

## 项目结构

```text
chronomem/
  store.py           # MVCC 存储、时间轴守卫、全文索引、多进程安全
  resolver.py        # 四态冲突消解
  retriever.py       # 当前态检索与时间旅行
  anchor_watcher.py  # 锚点路径约束与漂移检测
  tokenizer.py       # 中文二元分词与英文轻量词干
  visualizer.py      # 时间轴页面
  cli.py             # 命令行
benchmarks/          # ChronoBench-100（随仓库发布，不进安装包）
tests/               # 单元测试与 README 冒烟测试
docs/requirements/   # PRD（v2.0 现行，v1.0 归档）
docs/plan/           # 改造清单
.github/             # CI、issue 与 PR 模板
```

## 测试与检查

```bash
pytest
pytest --cov=chronomem --cov=benchmarks
ruff check .
mypy
```

`tests/test_readme.py` 会把本页面里的命令逐条运行，并核对其中的输出和评测数字与仓库一致。

## 参与贡献

见 [CONTRIBUTING.md](https://github.com/Grove-ovo/chronomem/blob/main/CONTRIBUTING.md)、[CODE_OF_CONDUCT.md](https://github.com/Grove-ovo/chronomem/blob/main/CODE_OF_CONDUCT.md) 和
[SECURITY.md](https://github.com/Grove-ovo/chronomem/blob/main/SECURITY.md)。版本变更记录在 [CHANGELOG.md](https://github.com/Grove-ovo/chronomem/blob/main/CHANGELOG.md)。

## 研发记录

v0.1 的功能经 GitHub PR 合入 `main`：

| Issue | 内容 | PR |
|---|---|---|
| #1 | MVCC 存储引擎 + 不变量单测 | [#7](https://github.com/Grove-ovo/chronomem/pull/7) |
| #2 | 四态冲突消解状态机 | [#8](https://github.com/Grove-ovo/chronomem/pull/8) |
| #3 | AST 锚点失效检测器 | [#9](https://github.com/Grove-ovo/chronomem/pull/9) |
| #4 | 时效感知检索器 + as_of | [#10](https://github.com/Grove-ovo/chronomem/pull/10) |
| #5 | ChronoBench-100 + 三大基线 | [#11](https://github.com/Grove-ovo/chronomem/pull/11) |
| #6 | 四基线实测报告 + 可视化器 + README | [#12](https://github.com/Grove-ovo/chronomem/pull/12) |

## License

[MIT](https://github.com/Grove-ovo/chronomem/blob/main/LICENSE)
