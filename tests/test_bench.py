"""ChronoBench-100 dataset, baseline systems and report (PRD v2.0, FR-E01 and FR-E06)."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest
from benchmarks.dataset import (
    ABSTAIN,
    CATEGORIES,
    PER_CATEGORY,
    build_chronobench_100,
    dataset_summary,
)
from benchmarks.metrics import evaluate_records, slot_prf1
from benchmarks.report import (
    LIMITATIONS,
    METHOD_NOTES,
    SYSTEM_ORDER,
    _headline,
    write_reports,
)
from benchmarks.runner import run_benchmark
from benchmarks.systems import ChronoMemSystem, count_tokens


# --------------------------------------------------------------------- #
# dataset structure & determinism
# --------------------------------------------------------------------- #
def test_dataset_has_100_samples_across_5_categories():
    samples = build_chronobench_100()
    assert len(samples) == 100
    summary = dataset_summary(samples)
    assert summary["by_category"] == dict.fromkeys(CATEGORIES, PER_CATEGORY)
    assert summary["queries"] >= 100


def test_dataset_generation_is_deterministic():
    a = json.dumps(build_chronobench_100(), sort_keys=True, ensure_ascii=False)
    b = json.dumps(build_chronobench_100(), sort_keys=True, ensure_ascii=False)
    assert a == b


def test_the_dataset_file_is_what_the_generator_produces():
    """PRD v2.0 §9.4 rule 1: the data is frozen before the test. The file in
    the repository is the generator's output for the published seed, never
    edited by hand."""
    frozen = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "data"
         / "chronobench_100.json").read_text(encoding="utf-8"))
    assert frozen["seed"] == 20261111
    assert frozen["samples"] == build_chronobench_100(frozen["seed"])


def test_reversal_samples_have_3_to_5_reversals():
    samples = build_chronobench_100()
    revs = [s for s in samples if s["category"] == "reversal"]
    assert all(3 <= s["n_reversals"] <= 5 for s in revs)


def test_partial_update_final_config_is_initial_plus_updates():
    samples = build_chronobench_100()
    partials = [s for s in samples if s["category"] == "partial_update"]
    for s in partials:
        changed = {k: v for k, v in s["final_config"].items()
                   if s["initial_config"].get(k) != v}
        assert 2 <= len(changed) <= 4
        # all untouched fields preserved
        for k, v in s["initial_config"].items():
            if k not in changed:
                assert s["final_config"][k] == v


def test_multi_session_streams_across_categories():
    samples = build_chronobench_100()
    for s in samples:
        assert s["n_sessions"] >= 2
        turn_ids = [t["turn_id"] for sess in s["sessions"] for t in sess["turns"]]
        assert turn_ids == sorted(turn_ids)


def test_retraction_queries_carry_abstain_ground_truth():
    samples = build_chronobench_100()
    for s in (x for x in samples if x["category"] == "retraction"):
        kinds = {q["expected_reason"] for q in s["queries"]}
        assert kinds == {"retracted", "no_evidence"}
        assert all(q["expected"] == ABSTAIN for q in s["queries"])


def test_anchor_samples_have_workspace_and_drift_query():
    samples = build_chronobench_100()
    for s in (x for x in samples if x["category"] == "anchor_drift"):
        assert s["workspace_events"], "anchor samples need a refactor event"
        q1 = s["queries"][0]
        assert q1["expected"] == ABSTAIN and q1["expected_reason"] == "anchor_drifted"
        q2 = s["queries"][1]
        assert q2["expected"] != ABSTAIN  # control query stays answerable


# --------------------------------------------------------------------- #
# token metering
# --------------------------------------------------------------------- #
def test_count_tokens_is_sane():
    assert count_tokens("hello world") >= 2
    assert count_tokens("退款规则") >= 3  # bigram-ish meter, never zero
    assert count_tokens("") == 0


# --------------------------------------------------------------------- #
# metric units
# --------------------------------------------------------------------- #
def test_slot_prf1_perfect_and_degraded():
    gold = {"a": 1, "b": 2, "c": 3}
    p, r, f1 = slot_prf1({"a": 1, "b": 2, "c": 3}, gold)
    assert (p, r, f1) == (1.0, 1.0, 1.0)
    # one missing + one wrong value
    p, r, f1 = slot_prf1({"a": 1, "b": 9}, gold)
    assert p == 0.5 and r == 1 / 3 and 0 < f1 < 0.6
    p, r, f1 = slot_prf1(None, gold)
    assert (p, r, f1) == (0.0, 0.0, 0.0)


def test_evaluate_records_aggregates():
    recs = [
        {"system": "X", "category": "reversal", "query_type": "current",
         "expected": "PG", "expected_reason": None, "abstained": False,
         "reason": None, "value": "PG", "slots": None,
         "context_poisoned": 0, "context_total": 2, "context_tokens": 40},
        {"system": "X", "category": "reversal", "query_type": "current",
         "expected": "PG", "expected_reason": None, "abstained": False,
         "reason": None, "value": "MySQL", "slots": None,
         "context_poisoned": 2, "context_total": 2, "context_tokens": 40},
        {"system": "X", "category": "partial_update", "query_type": "current",
         "expected": None, "expected_reason": None, "abstained": False,
         "reason": None, "value": None, "slots": {"a": 1, "b": 2, "c": 3},
         "expected_slots": {"a": 1, "b": 2, "c": 3},
         "context_poisoned": 0, "context_total": 1, "context_tokens": 30},
        {"system": "X", "category": "retraction", "query_type": "current",
         "expected": ABSTAIN, "expected_reason": "retracted", "abstained": True,
         "reason": "retracted", "value": None, "slots": None,
         "context_poisoned": 0, "context_total": 0, "context_tokens": 0},
    ]
    out = evaluate_records(recs)["per_system"]["X"]
    assert out["Temporal_State_Acc"] == 0.5
    assert out["Stale_Poisoning_Rate"] == pytest.approx(2 / 5)
    assert out["Slot_Merge_F1"] == 1.0
    assert out["Abstention_Acc"] == 1.0


# --------------------------------------------------------------------- #
# end-to-end pipeline on a small subset
# --------------------------------------------------------------------- #
def _subset(n=3):
    samples = build_chronobench_100()
    by_cat = {}
    for s in samples:
        by_cat.setdefault(s["category"], []).append(s)
    return [s for cat in CATEGORIES for s in by_cat[cat][:n]]


def test_runner_end_to_end_on_subset():
    result = run_benchmark(samples=_subset())
    assert result["n_samples"] == 15
    per_system = result["metrics"]["per_system"]
    assert set(per_system) == {"ChronoMem", "Naive Vector RAG",
                               "Sliding Window", "Full-Context"}
    # every query answered by every system (3+3 reversal/partial ×1,
    # retraction/asof/anchor ×2 each → 3+3+6+6+6 = 24)
    assert all(m["n_queries"] == 24 for m in per_system.values())

    chrono = per_system["ChronoMem"]
    assert chrono["Stale_Poisoning_Rate"] == 0.0, (
        "ChronoMem must never leak stale records into context")
    assert chrono["Temporal_State_Acc"] == 1.0
    assert chrono["Slot_Merge_F1"] == 1.0
    assert chrono["Abstention_Acc"] == 1.0
    assert chrono["As_Of_Acc"] == 1.0


def test_chronomem_outperforms_naive_rag_on_subset():
    result = run_benchmark(samples=_subset())
    per_system = result["metrics"]["per_system"]
    chrono, naive = per_system["ChronoMem"], per_system["Naive Vector RAG"]
    assert chrono["Temporal_State_Acc"] > naive["Temporal_State_Acc"]
    assert chrono["Stale_Poisoning_Rate"] < naive["Stale_Poisoning_Rate"]
    assert chrono["Abstention_Acc"] > naive["Abstention_Acc"]


def test_full_context_has_high_poisoning():
    result = run_benchmark(samples=_subset())
    per_system = result["metrics"]["per_system"]
    # full-context keeps every historical statement in play
    assert per_system["Full-Context"]["Stale_Poisoning_Rate"] > 0.4


# --------------------------------------------------------------------- #
# ChronoMem's audited context
# --------------------------------------------------------------------- #
def test_chronomem_context_lists_each_atom_once():
    """The system used to compare a key triple against key pairs, an always-true
    check that put the authoritative atom into the context a second time."""
    with tempfile.TemporaryDirectory() as workdir:
        system = ChronoMemSystem(workdir)
        for turn_id, value in ((1, {"timeout": 5, "retries": 3}), (2, {"timeout": 30})):
            system.ingest_turn(
                {"turn_id": turn_id, "session_id": 1, "text": "svc 配置",
                 "statement": {"entity": "svc", "slot": "cfg", "value": value,
                               "op": "set"}},
                workdir)
        answer = system.answer(
            {"type": "current", "turn_id": 3, "text": "svc 的配置", "entity": "svc",
             "slot": "cfg"}, workdir)
        assert answer.value == {"timeout": 30, "retries": 3}
        assert [(c["entity"], c["slot"], c["value"]) for c in answer.context] == [
            ("svc", "cfg", {"timeout": 30, "retries": 3})]
        system.close()


def test_answerable_queries_get_exactly_one_context_item():
    """Full run: 60 current-state queries abstain with an empty context, the
    other 60 are answered from exactly one item each."""
    result = run_benchmark()
    sizes = Counter(r["context_total"] for r in result["records"]
                    if r["system"] == "ChronoMem" and r["query_type"] == "current")
    assert sizes == Counter({0: 60, 1: 60})


# --------------------------------------------------------------------- #
# the published report is reproducible
# --------------------------------------------------------------------- #
PUBLISHED = Path(__file__).resolve().parents[1] / "reports" / "chronobench_results.json"
# token counts change with the tokenizer (tiktoken or the offline fallback);
# every other figure is a property of the code and the dataset
STABLE_METRICS = (
    "Temporal_State_Acc", "Stale_Poisoning_Rate", "Slot_Merge_F1", "Abstention_Acc",
    "As_Of_Acc", "False_Abstention_Rate", "n_context_items", "n_poisoned_items",
    "n_queries",
)


def _stable(metrics):
    return {k: metrics[k] for k in STABLE_METRICS}


def test_full_run_matches_the_published_report():
    """Bit for bit: the averages use an exact sum, so the figures do not
    depend on the interpreter that produced them."""
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    fresh = run_benchmark()["metrics"]
    for name, metrics in published["metrics"].items():
        assert _stable(metrics) == _stable(fresh["per_system"][name]), name
    assert published["per_category"] == fresh["per_category"]


def test_published_report_was_written_by_this_code():
    """Everything in the tracked report that depends on neither the tokenizer
    nor the machine is the text this module writes for the tracked figures."""
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    text = PUBLISHED.with_suffix(".md").read_text(encoding="utf-8")
    for block in (METHOD_NOTES, LIMITATIONS, _headline(published["metrics"])):
        assert block in text, block[:40]


def test_report_conclusion_is_worded_by_the_numbers():
    """The conclusion compares ChronoMem with the best baseline on every
    metric. A tie is called a tie and a loss is called a loss."""
    base = {"Temporal_State_Acc": 1.0, "Stale_Poisoning_Rate": 0.5,
            "Slot_Merge_F1": 1.0, "Abstention_Acc": 1.0, "As_Of_Acc": 1.0,
            "Avg_Context_Tokens_Per_Query": 40.0}
    mine = dict(base, Stale_Poisoning_Rate=0.0, Avg_Context_Tokens_Per_Query=7.0)
    metrics = {"ChronoMem": mine, **{name: dict(base) for name in SYSTEM_ORDER[1:]}}
    text = _headline(metrics)
    assert "最新状态准确率持平（100.0%）" in text
    assert "更高" not in text and "更低" not in text

    # Full-Context is the best baseline on abstention, every baseline is
    # behind on the latest state, and Full-Context is the leanest
    metrics["Full-Context"].update(
        Abstention_Acc=0.5, Temporal_State_Acc=0.25, Avg_Context_Tokens_Per_Query=5.0)
    for name in ("Sliding Window", "Naive Vector RAG"):
        metrics[name].update(Abstention_Acc=0.25, Temporal_State_Acc=0.25)
    text = _headline(metrics)
    assert "拒答准确率更高（100.0% 对 50.0%，Full-Context）" in text
    assert "最新状态准确率更高（100.0% 对 25.0%，Full-Context）" in text
    assert "基线中最少的是 Full-Context（5）" in text

    # Sliding Window is the best baseline here, and ChronoMem is behind it
    mine["Slot_Merge_F1"], metrics["Sliding Window"]["Slot_Merge_F1"] = 0.8, 0.9
    for name in ("Full-Context", "Naive Vector RAG"):
        metrics[name]["Slot_Merge_F1"] = 0.5
    text = _headline(metrics)
    assert "槽位合并 F1更低（80.0% 对 90.0%，Sliding Window）" in text

    # a run without such queries has no figure, and says so
    for figures in metrics.values():
        figures["As_Of_Acc"] = None
    assert "时间旅行准确率没有数据" in _headline(metrics)


def test_a_report_can_be_written_for_a_subset_of_one_category(tmp_path):
    """The library takes any subset of the samples. One that happens to hold
    a single category must not crash on the categories it lacks."""
    samples = build_chronobench_100(20261111)[:5]
    assert {sample["category"] for sample in samples} == {"reversal"}
    paths = write_reports(run_benchmark(samples=samples, seed=20261111),
                          out_dir=str(tmp_path), samples=samples, seed=20261111)
    text = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "| reversal | 5 |" in text
    assert "| partial_update | 0 |" in text and "| as_of | 0 |" in text
    assert "数据集：5 组多会话冲突演化样本（reversal×5）" in text
    # and nothing is claimed about figures the subset cannot have
    assert "Slot_Merge_F1持平" not in text and "槽位合并 F1没有数据" in text


def test_report_names_what_it_does_not_measure():
    """PRD v2.0 §9.4: the baseline implementations are described as they are,
    and the report says that it measures neither extraction nor retrieval."""
    limitations = " ".join(LIMITATIONS.split())
    for statement in ("全程没有调用语言模型", "不衡量抽取", "标准答案里的键",
                      "不调用 模型做摘要", "TF-IDF 稀疏向量", "不能外推为生产环境的效果"):
        assert statement in limitations, statement
    assert "Sliding Window | 最近 3 个会话的记录，原样保留" in METHOD_NOTES
    assert "不是嵌入模型" in METHOD_NOTES


def test_report_header_reflects_the_run_that_produced_it(tmp_path):
    samples = _subset(1)
    paths = write_reports(run_benchmark(samples=samples, seed=999),
                          out_dir=str(tmp_path), samples=samples, seed=999)
    text = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "- 数据集：5 组" in text
    assert "随机种子：999" in text
    assert "chronomem bench --samples 5 --seed 999" in text
    assert "74" not in text  # no hard-coded test count
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert data["dataset"]["samples"] == 5

    paths = write_reports(run_benchmark(), out_dir=str(tmp_path / "full"))
    text = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "- 数据集：100 组" in text and "随机种子：20261111" in text
    assert "chronomem bench                 # 全量 100 组评测" in text


def test_floating_averages_use_an_exact_sum():
    """``sum()`` of floats changed its algorithm in Python 3.12. A published figure
    must not depend on the interpreter, so averages use an exact sum."""
    from benchmarks.metrics import _mean

    # a left-to-right sum loses the 1.0 next to 1e16 and would return 0.0
    assert _mean([1e16, 1.0, -1e16]) == 1 / 3
