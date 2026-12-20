"""Markdown report writer for ChronoBench-100 results."""

from __future__ import annotations

import json
import platform
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.dataset import dataset_summary
from benchmarks.systems import TOKENIZER, TOKENIZER_IS_APPROXIMATE

__all__ = ["write_reports"]

SYSTEM_ORDER = ["ChronoMem", "Full-Context", "Sliding Window", "Naive Vector RAG"]

METHOD_NOTES = """\
### 评测方法（确定性 harness，隔离记忆管理能力）

四套系统观察**同一条多会话对话流**（每轮携带结构化 statement 元数据，
对全部系统同等可见，从而隔离记忆管理能力、排除 NLU 抽取差异干扰）：

| 系统 | 记忆组织方式 | 时间感知 | 代码感知 |
|---|---|---|---|
| **ChronoMem** | MVCC 版本链 + 四态冲突消解 + 锚点指纹 | `valid_from/to_turn` 精确窗口 | AST 符号 SHA256 指纹 |
| Full-Context | 全量原始对话扫描 | 按轮次过滤 | 无 |
| Sliding Window | 最近 3 个会话的记录，原样保留；窗口外的会话丢弃；不做摘要 | 无（只有最新态） | 无 |
| Naive Vector RAG | 全量切块 TF-IDF 稀疏向量 Top-K（词法，不是嵌入模型） | 无 | 无 |

指标编号与定义对应 PRD v2.0 §9.2：

* **Temporal_State_Acc**（TSA）= 严格采纳最新有效状态作答的查询数 / 经历过状态覆写的查询总数（reversal 类）；
* **Stale_Poisoning_Rate**（SPR）= 当前态查询注入上下文的过期/撤销/漂移条目数 / 注入上下文总条数（逐条按 ground-truth 演化账本审计）；
* **Slot_Merge_F1**（SMF）= 局部修改后最终槽位集合 vs Ground-Truth 的字段级 P/R/F1（partial_update 类，值错误的字段同时计入 FP 与 FN）；
* **Abstention_Acc**（AA）= 拒答类查询（已撤销 / 从未提及 / 锚点漂移）中准确识别并拒答的比例（严格模式：拒答原因也必须正确）；
* **As_Of_Acc**（AOA）= 时间旅行查询中严格还原目标时点状态的查询数 / 时间旅行查询总数。
"""

# PRD v2.0 §9.4 lists what an evaluation has to say about itself. A report
# travels without the README, so it carries these statements itself.
LIMITATIONS = """\
### 局限（读结论前必看）

* **四套系统都是规则实现，全程没有调用语言模型。** 本报告衡量的是记忆管理，
  不衡量抽取或作答的模型能力。
* **不衡量抽取。** 对话的每一轮都附带结构化的 statement 元数据（实体、槽位、值、操作），
  四套系统同等可见。
* **不衡量检索。** 作答时直接使用查询给出的 `(entity, slot)`，也就是标准答案里的键。
  按这个做法得到的数字不是检索质量，也不构成 PRD v2.0 §9.4 第 2 条意义上的检索评测；
  去掉这一输入是 ChronoBench v2 的内容（PRD FR-E01）。
* **数据是合成的。** 样本由模板程序化生成，比真实对话简单、规整。结论只说明在这套合成
  数据上几种记忆管理方式的差别，不能外推为生产环境的效果。
* **基线是为对照写的简化实现**，不代表这些做法的最优形态。其中 Sliding Window 不调用
  模型做摘要，只保留最近 3 个会话的记录；Naive Vector RAG 的向量是 TF-IDF 稀疏向量
  （词法），不是嵌入模型的稠密向量。
* **ChronoMem 的污染率是结构性的。** 当前态检索只可能返回现行记忆，这是设计保证加
  测试确认，不是统计意义上的优势。
"""

# (metric, label) of the accuracy figures the conclusion compares
ACCURACY_METRICS: tuple[tuple[str, str], ...] = (
    ("Temporal_State_Acc", "最新状态准确率"),
    ("Slot_Merge_F1", "槽位合并 F1"),
    ("Abstention_Acc", "拒答准确率"),
    ("As_Of_Acc", "时间旅行准确率"),
)


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "—"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.1f}"


def _headline(metrics: dict[str, dict[str, Any]]) -> str:
    """The conclusion paragraph, worded by the numbers.

    ChronoMem is compared with the *best* baseline on each metric, never with
    a chosen one, and a tie is called a tie.
    """
    baselines = SYSTEM_ORDER[1:]
    chrono = metrics["ChronoMem"]

    poisoning = "、".join(
        f"{name} {_fmt(metrics[name]['Stale_Poisoning_Rate'])}" for name in baselines)
    comparisons = []
    for key, label in ACCURACY_METRICS:
        rival = max(baselines, key=lambda name: _rank(metrics[name][key]))
        mine, theirs = chrono[key], metrics[rival][key]
        if mine is None or theirs is None:
            comparisons.append(f"{label}没有数据")
        elif mine == theirs:
            comparisons.append(f"{label}持平（{_fmt(mine)}）")
        else:
            word = "更高" if mine > theirs else "更低"
            comparisons.append(f"{label}{word}（{_fmt(mine)} 对 {_fmt(theirs)}，{rival}）")

    tokens = "Avg_Context_Tokens_Per_Query"
    leanest = min(baselines, key=lambda name: metrics[name][tokens])
    return (
        f"**关键结论**：ChronoMem 当前态查询的过期记忆污染率为 "
        f"**{_fmt(chrono['Stale_Poisoning_Rate'])}**（{poisoning}）。"
        f"与三套基线中最好的一套逐项比较：{'，'.join(comparisons)}；"
        f"每查询上下文 {chrono[tokens]:.0f} Token，"
        f"基线中最少的是 {leanest}（{metrics[leanest][tokens]:.0f}）。"
    )


def _rank(value: float | None) -> tuple[bool, float]:
    """Sort key for a figure that may be missing: a missing one ranks lowest."""
    return (value is not None, value if value is not None else 0.0)


def write_reports(
    result: dict[str, Any],
    out_dir: str = "reports",
    samples: list[dict[str, Any]] | None = None,
    seed: int = 20261111,
) -> dict[str, str]:
    """Write the Markdown report and the raw JSON next to it.

    ``samples`` are the samples that were actually run; they decide what the
    header reports. Without them the full dataset for ``seed`` is assumed.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = result["metrics"]["per_system"]
    by_cat = result["metrics"]["per_category"]

    if samples is None:
        from benchmarks.dataset import build_chronobench_100
        samples = build_chronobench_100(seed)
    ds = dataset_summary(samples)

    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = []
    ap = lines.append

    ap("# ChronoBench-100 四基线横向评测报告（ChronoMem）")
    ap("")
    ap(f"- 生成时间：{now}")
    cat_str = "、".join(f"{c}×{n}" for c, n in ds["by_category"].items())
    ap(f"- 数据集：{ds['samples']} 组多会话冲突演化样本（{cat_str}），共 {ds['queries']} 条评测查询")
    ap(f"- 运行环境：Python {platform.python_version()} / SQLite {sqlite3.sqlite_version}")
    ap(f"- 随机种子：{seed}（数据集与基线全部确定性可复现）")
    ap(f"- Token 计量：{TOKENIZER}")
    if TOKENIZER_IS_APPROXIMATE:
        ap("  （未安装 tiktoken，Token 数为近似值；"
           "`pip install \"chronomem[eval]\"` 后重跑可得 BPE 计量）")
    ap("")
    ap(METHOD_NOTES)
    ap("")
    ap(LIMITATIONS)
    ap("")

    # ---------------- headline table ---------------- #
    ap("## 1. 四大核心指标总表")
    ap("")
    ap("| 系统 | Temporal_State_Acc ↑ | Stale_Poisoning_Rate ↓ | Slot_Merge_F1 ↑ | Abstention_Acc ↑ | As_Of_Acc ↑ | 误拒答率 ↓ | 平均上下文 Tokens/查询 ↓ |")
    ap("|---|---|---|---|---|---|---|---|")
    for name in SYSTEM_ORDER:
        m = metrics[name]
        ap(f"| **{name}** | {_fmt(m['Temporal_State_Acc'])} | "
           f"{_fmt(m['Stale_Poisoning_Rate'])} | {_fmt(m['Slot_Merge_F1'])} | "
           f"{_fmt(m['Abstention_Acc'])} | {_fmt(m['As_Of_Acc'])} | "
           f"{_fmt(m['False_Abstention_Rate'])} | {m['Avg_Context_Tokens_Per_Query']:.0f} |")
    ap("")
    ap(_headline(metrics))
    ap("")

    # ---------------- per-category ---------------- #
    ap("## 2. 分类别表现")
    ap("")
    cat_titles = {
        "reversal": ("Cat-1 单属性多次反转（3~5 次改口）", "Accuracy（当前态严格最新）"),
        "partial_update": ("Cat-2 多字段配置局部增量修改", "Slot_Merge_F1"),
        "retraction": ("Cat-3 显式撤销与无证据拒答陷阱", "Accuracy（拒答原因严格匹配）"),
        "as_of": ("Cat-4 历史时点回溯（时间旅行）", "As_Of_Acc"),
        "anchor_drift": ("Cat-5 代码重构锚点漂移", "Accuracy（漂移拒答+控制组正常作答联合）"),
    }
    for cat, (title, metric_label) in cat_titles.items():
        ap(f"### {title}")
        ap("")
        ap(f"| 系统 | {metric_label} |")
        ap("|---|---|")
        for name in SYSTEM_ORDER:
            val = by_cat.get(cat, {}).get(name, {})
            v = next(iter(val.values())) if val else None
            ap(f"| **{name}** | {_fmt(v)} |")
        ap("")

    # ---------------- poisoning audit detail ---------------- #
    ap("## 3. 过期记忆污染审计明细")
    ap("")
    ap("| 系统 | 注入上下文条目总数 | 其中过期/撤销/漂移条目 | 污染率 |")
    ap("|---|---|---|---|")
    for name in SYSTEM_ORDER:
        m = metrics[name]
        ap(f"| **{name}** | {m['n_context_items']} | {m['n_poisoned_items']} | "
           f"{_fmt(m['Stale_Poisoning_Rate'])} |")
    ap("")
    ap("> ChronoMem 的当前态检索硬性过滤 `status != 'active'` 的全部版本，"
       "`retracted` / `anchor_drifted` 槽位以显式状态提示（notice）返回而非检索结果，"
       "因此污染率结构性为 0。")
    ap("")

    # ---------------- dataset ---------------- #
    ap("## 4. 数据集构成")
    ap("")
    ap("| 类别 | 样本数 | 考察能力 |")
    ap("|---|---|---|")
    cat_desc = {
        "reversal": "跨会话偏好反转后只采纳最新 active 状态",
        "partial_update": "局部字段修改时未提及字段零丢失（MERGE_PARTIAL 深度合并）",
        "retraction": "显式撤销/从未提及的槽位正确拒答",
        "as_of": "valid_from/to 窗口精确还原历史世界状态",
        "anchor_drift": "绑定文件/AST 符号被重构后拒绝引用失效记忆",
    }
    for cat in cat_desc:
        # a subset handed to the library need not hold every category
        ap(f"| {cat} | {ds['by_category'].get(cat, 0)} | {cat_desc[cat]} |")
    ap("")

    ap("## 5. 复现")
    ap("")
    ap("```bash")
    if len(samples) == 100 and seed == 20261111:
        ap("chronomem bench                 # 全量 100 组评测，生成 reports/chronobench_results.md")
    else:
        ap(f"chronomem bench --samples {len(samples)} --seed {seed}   # 生成 reports/chronobench_results.md")
    ap("chronomem visualize --demo      # 生成记忆版本链时间轴可视化 visualizer/index.html")
    ap("pytest                           # 单元测试，含 MVCC 不变量的随机压力测试")
    ap("```")
    ap("")

    md_path = out / "chronobench_results.md"
    # LF on every platform, like the report committed in the repository
    md_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    json_path = out / "chronobench_results.json"
    json_path.write_text(json.dumps({
        "generated_at": now,
        "dataset": ds,
        "metrics": metrics,
        "per_category": by_cat,
    }, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    return {"markdown": str(md_path), "json": str(json_path)}
