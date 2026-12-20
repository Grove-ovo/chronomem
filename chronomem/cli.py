"""ChronoMem command-line interface.

Subcommands: add / retract / retrieve / as-of / verify-anchors / inspect /
bench / visualize.

Exit codes are a stable contract for the agents and scripts calling this:

===  =====================================================================
 0   success
 1   runtime error (for example an unreadable database)
 2   usage error (reported by argparse)
 3   nothing was done (``retract`` on a slot that has no active version)
 4   request rejected (time going backwards on a key, unusable anchor)
 5   invariant violations found (only checked with ``--strict``)
===  =====================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from chronomem import __version__
from chronomem.anchor_watcher import (
    AnchorError,
    AnchorWatcher,
    fingerprint_status,
)
from chronomem.resolver import ConflictResolver, Resolution
from chronomem.retriever import Retriever
from chronomem.store import Atom, MemoryStore, TimeOrderError
from chronomem.visualizer import render_visualizer

__all__ = [
    "EXIT_ERROR",
    "EXIT_INVARIANTS",
    "EXIT_NOOP",
    "EXIT_OK",
    "EXIT_REJECTED",
    "EXIT_USAGE",
    "build_demo_store",
    "build_parser",
    "main",
]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOOP = 3
EXIT_REJECTED = 4
EXIT_INVARIANTS = 5


def _parse_value(raw: str) -> Any:
    """JSON first (dict/list/number/bool), plain string otherwise."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _open_store(db_path: str) -> MemoryStore:
    return MemoryStore(db_path)


def _strict_violations(store: MemoryStore, args: argparse.Namespace) -> list[str]:
    """Invariant violations, checked only where ``--strict`` asks for it."""
    if not args.strict:
        return []
    violations = store.verify_invariants()
    print("invariant_violations:", violations or "none")
    return violations


@contextlib.contextmanager
def _store(db_path: str) -> Iterator[MemoryStore]:
    """The store of one command, closed on every path including failure."""
    store = _open_store(db_path)
    try:
        yield store
    finally:
        store.close()


def _exit_code(args: argparse.Namespace, violations: list[str]) -> int:
    """With ``--strict``, invariant violations fail the command."""
    return EXIT_INVARIANTS if (args.strict and violations) else EXIT_OK


# --------------------------------------------------------------------- #
# demo store builder (for `visualize --demo`)
# --------------------------------------------------------------------- #
def build_demo_store(db_path: str, workdir: str) -> MemoryStore:
    """Build a narrative demo store: reversals + partial merge + retract +
    anchor drift, so the timeline shows all four lifecycle states."""
    store = _open_store(db_path)
    resolver = ConflictResolver(store, namespace="demo")
    watcher = AnchorWatcher(store)
    workspace = Path(workdir)
    (workspace / "src").mkdir(parents=True, exist_ok=True)
    service = workspace / "src" / "payment.py"
    service.write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        '        """Refund an amount."""\n'
        "        return -amount\n",
        encoding="utf-8",
    )

    resolver.write("user_alice", "database", "MySQL", 1)
    resolver.write("user_alice", "database", "PostgreSQL", 4)       # SUPERSEDE
    resolver.write("user_alice", "database", "SQLite", 7)           # SUPERSEDE
    resolver.write("user_alice", "editor", "vim", 2)
    resolver.write("deploy", "retry_config",
                   {"max_attempts": 3, "backoff_s": 1, "timeout_s": 15,
                    "strategy": "exponential"}, 3)                 # ADD (dict)
    resolver.write("deploy", "retry_config", {"timeout_s": 30}, 5)  # MERGE_PARTIAL
    resolver.write("deploy", "retry_config", {"strategy": "linear"}, 6)  # MERGE_PARTIAL
    resolver.retract("user_alice", "editor", 8)                     # RETRACT
    resolver.write("user_alice", "editor", "neovim", 9)             # re-ADD

    # anchor-bound engineering memory + a later refactor that drifts it
    watcher.bind(
        "svc_payment", "refund_entry",
        {"module": "src/payment.py", "entry": "RefundService.process"},
        10, "src/payment.py::RefundService.process", workspace, namespace="demo",
    )
    service.write_text(
        "class RefundService:\n"
        "    def process_v2(self, amount):\n"
        "        return -amount\n",
        encoding="utf-8",
    )
    watcher.verify_anchors(workspace, namespace="demo")             # → anchor_drifted
    return store


# --------------------------------------------------------------------- #
# subcommand handlers
# --------------------------------------------------------------------- #
def cmd_add(args: argparse.Namespace) -> int:
    anchor_sha: str | None = None
    if args.anchor:
        try:
            anchor_sha, reason = fingerprint_status(args.workspace, args.anchor)
        except AnchorError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_REJECTED
        if anchor_sha is None:
            print(f"error: anchor {args.anchor!r}: {reason}. The file or symbol "
                  "must exist inside the workspace before a memory can be "
                  "bound to it.", file=sys.stderr)
            return EXIT_REJECTED
    with _store(args.db) as store:
        resolver = ConflictResolver(store, namespace=args.namespace)
        result = resolver.write(
            args.entity, args.slot, _parse_value(args.value), args.turn,
            source_turn_id=args.source_turn_id, anchor_path=args.anchor,
            anchor_sha256=anchor_sha)
        atom = result.new_atom
        if atom is None:  # only RETRACT has no new atom, and write() never retracts
            raise RuntimeError("internal error: the write produced no atom")
        op = result.operation.value
        detail = ""
        if result.operation == Resolution.MERGE_PARTIAL:
            detail = f" → merged snapshot: {json.dumps(atom.value, ensure_ascii=False)}"
        print(f"[{op}] {args.namespace}/{args.entity}/{args.slot} "
              f"atom #{atom.atom_id}{detail}")
        violations = store.verify_invariants()
        print("invariant_violations:", violations or "none")
        return _exit_code(args, violations)


def cmd_retract(args: argparse.Namespace) -> int:
    with _store(args.db) as store:
        resolver = ConflictResolver(store, namespace=args.namespace)
        result = resolver.retract(args.entity, args.slot, args.turn)
        if result.old_atom is None:
            print(f"[RETRACT] no active atom for {args.namespace}/{args.entity}/{args.slot} "
                  "— nothing to retract")
            return EXIT_NOOP
        print(f"[RETRACT] atom #{result.old_atom.atom_id} → retracted at turn {args.turn}")
        violations = store.verify_invariants()
        print("invariant_violations:", violations or "none")
        return _exit_code(args, violations)


def cmd_retrieve(args: argparse.Namespace) -> int:
    with _store(args.db) as store:
        retriever = Retriever(store)
        result = retriever.retrieve_current(
            args.query, namespace=args.namespace, top_k=args.top_k,
            entity=args.entity, slot=args.slot)
        if not result.results:
            print("no active records matched.")
        for s in result.results:
            a = s.atom
            print(f"  #{a.atom_id} [{a.status}] {a.entity}/{a.slot} = "
                  f"{json.dumps(a.value, ensure_ascii=False)} "
                  f"(turn {a.valid_from_turn}→{a.valid_to_turn or '∞'}, "
                  f"score {s.score:.3f}, {','.join(s.match_reasons)})")
        for n in result.notices:
            print(f"  ⚠ notice [{n['type']}] {n['entity']}/{n['slot']} "
                  f"(atom #{n['atom_id']}) — 该槽位不可作答，应拒答/重新核实")
        print(f"poisoning_ratio: {result.poisoning_ratio:.3f}")
        return _exit_code(args, _strict_violations(store, args))


def cmd_as_of(args: argparse.Namespace) -> int:
    with _store(args.db) as store:
        retriever = Retriever(store)
        result = retriever.retrieve_as_of(
            args.turn, args.query or None, namespace=args.namespace,
            entity=args.entity, slot=args.slot)
        if not result.results:
            print(f"world state at turn {args.turn}: empty.")
        for s in result.results:
            a = s.atom
            print(f"  #{a.atom_id} {a.entity}/{a.slot} = "
                  f"{json.dumps(a.value, ensure_ascii=False)} "
                  f"(live at turn {args.turn}: {a.valid_from_turn}→{a.valid_to_turn or '∞'})")
        return _exit_code(args, _strict_violations(store, args))


def cmd_verify_anchors(args: argparse.Namespace) -> int:
    with _store(args.db) as store:
        watcher = AnchorWatcher(store)
        verdicts = watcher.verify_anchors(args.workspace, namespace=args.namespace)
        if not verdicts:
            print("no active anchor-bound atoms found.")
        marks = {"ok": "OK     ", "drifted": "DRIFTED", "unknown": "UNKNOWN"}
        for v in verdicts:
            reason = f" ({v.reason})" if v.reason else ""
            print(f"  [{marks[v.verdict]}] atom #{v.atom_id} ← {v.anchor_path}{reason}")
        violations = store.verify_invariants()
        print("invariant_violations:", violations or "none")
        return _exit_code(args, violations)


def cmd_inspect(args: argparse.Namespace) -> int:
    with _store(args.db) as store:
        atoms = store.all_atoms(namespace=args.namespace)
        if not atoms:
            print("store is empty.")
        by_key: dict[tuple[str, str, str], list[Atom]] = {}
        for a in atoms:
            by_key.setdefault((a.namespace, a.entity, a.slot), []).append(a)
        violations = store.verify_invariants()
        print(f"{len(atoms)} atoms across {len(by_key)} version chains "
              f"(invariant violations: {violations or 'none'})\n")
        for (ns, ent, slot), versions in sorted(by_key.items()):
            print(f"[{ns}] {ent} · {slot}")
            for v in versions:
                sup = f" supersedes #{v.supersedes}" if v.supersedes else ""
                sup2 = f" superseded_by #{v.superseded_by}" if v.superseded_by else ""
                print(f"  #{v.atom_id:<4} {v.status:<14} t{v.valid_from_turn}→"
                      f"{v.valid_to_turn if v.valid_to_turn is not None else '∞':<4} "
                      f"{json.dumps(v.value, ensure_ascii=False)[:70]}{sup}{sup2}")
            print()
        return _exit_code(args, violations)


def _harness_roots() -> list[Path]:
    """Where the ChronoBench harness may be found.

    The harness ships with the repository and is not installed (FR-O06). It is
    looked up next to the ``chronomem`` package, which covers a checkout and an
    editable install wherever the command is started from, then in the working
    directory. An installed wheel has neither.
    """
    return [Path(__file__).resolve().parent.parent, Path.cwd()]


def _load_harness() -> tuple[Any, Any, Any]:
    """``build_chronobench_100``, ``run_benchmark``, ``write_reports``.

    Raises ``ModuleNotFoundError`` when the harness cannot be found.
    """
    try:
        import benchmarks.dataset  # noqa: F401
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "benchmarks":
            raise
        # an editable install exposes only the declared packages, so the
        # harness is not on the import path until it is looked up
        for root in _harness_roots():
            if (root / "benchmarks" / "runner.py").is_file():
                sys.path.insert(0, str(root))
                break
        else:
            raise
    from benchmarks.dataset import build_chronobench_100
    from benchmarks.report import write_reports
    from benchmarks.runner import run_benchmark

    return build_chronobench_100, run_benchmark, write_reports


def cmd_bench(args: argparse.Namespace) -> int:
    try:
        build_chronobench_100, run_benchmark, write_reports = _load_harness()
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "benchmarks":
            raise
        print("error: the ChronoBench harness ships with the source repository, not "
              "with the installed package. Run `chronomem bench` from a checkout of "
              "https://github.com/Grove-ovo/chronomem", file=sys.stderr)
        return EXIT_ERROR

    samples = build_chronobench_100(args.seed)
    if args.samples and args.samples < 100:
        per_cat = max(1, args.samples // 5)
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for s in samples:
            by_cat.setdefault(s["category"], []).append(s)
        samples = [s for cat in by_cat for s in by_cat[cat][:per_cat]]
        print(f"running subset benchmark: {len(samples)} samples...")
    else:
        print(f"running full ChronoBench-100 ({len(samples)} samples, "
              f"{sum(len(s['queries']) for s in samples)} queries)...")
    result = run_benchmark(samples=samples, seed=args.seed)
    paths = write_reports(result, out_dir=args.out, samples=samples, seed=args.seed)
    print("\n=== 四大核心指标 ===")
    for name, m in result["metrics"]["per_system"].items():
        print(f"  {name:<18} TSA={m['Temporal_State_Acc']:.3f}  "
              f"POISON={m['Stale_Poisoning_Rate']:.3f}  F1={m['Slot_Merge_F1']:.3f}  "
              f"ABST={m['Abstention_Acc']:.3f}  ASOF={m['As_Of_Acc']:.3f}")
    print(f"\nreport: {paths['markdown']}")
    print(f"raw:    {paths['json']}")
    return EXIT_OK


def cmd_visualize(args: argparse.Namespace) -> int:
    if args.demo:
        with tempfile.TemporaryDirectory(prefix="chronomem-demo-") as td:
            store = build_demo_store(td + "/demo.db", td)
            with contextlib.closing(store):
                out = render_visualizer(store, args.out)
                n = store.count()
    else:
        with _store(args.db) as store:
            out = render_visualizer(store, args.out)
            n = store.count()
    print(f"visualizer written: {out} ({n} atoms embedded)")
    return EXIT_OK


# --------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chronomem",
        description="ChronoMem — 给 AI Agent 的长期记忆引擎：每条记忆带版本和生效区间",
        epilog="退出码：0 成功；1 运行错误；2 用法错误；3 无操作（如 retract 时无现行版本）；"
               "4 请求被拒绝（时序倒退 / 锚点不可用）；5 发现不变量违例（仅 --strict）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    p.add_argument("--db", default="chronomem.db", help="SQLite 数据库路径")
    p.add_argument("--strict", action="store_true",
                   help="校验不变量，发现违例时以退出码 5 结束")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("add", help="写入/更新一条记忆（四态消解）")
    sp.add_argument("--entity", required=True)
    sp.add_argument("--slot", required=True)
    sp.add_argument("--value", required=True, help="JSON 值或纯文本")
    sp.add_argument("--turn", type=int, default=1)
    sp.add_argument("--namespace", default="default")
    sp.add_argument("--anchor", default=None, help="锚点，如 src/x.py::Class.method")
    sp.add_argument("--workspace", default=".", help="锚点解析的工作区根目录")
    sp.add_argument("--source-turn-id", dest="source_turn_id", default=None)
    sp.set_defaults(func=cmd_add)

    sp = sub.add_parser("retract", help="显式撤销一条记忆")
    sp.add_argument("--entity", required=True)
    sp.add_argument("--slot", required=True)
    sp.add_argument("--turn", type=int, default=1)
    sp.add_argument("--namespace", default="default")
    sp.set_defaults(func=cmd_retract)

    sp = sub.add_parser("retrieve", help="当前态零污染混合检索")
    sp.add_argument("query")
    sp.add_argument("--namespace", default="default")
    sp.add_argument("--top-k", type=int, default=5)
    sp.add_argument("--entity", default=None)
    sp.add_argument("--slot", default=None)
    sp.set_defaults(func=cmd_retrieve)

    sp = sub.add_parser("as-of", help="时间旅行：还原历史轮次世界状态")
    sp.add_argument("turn", type=int)
    sp.add_argument("query", nargs="?", default="",
                    help="可选；省略时列出该轮次的全部世界状态")
    sp.add_argument("--namespace", default="default")
    sp.add_argument("--entity", default=None,
                    help="只列出这个实体的记忆")
    sp.add_argument("--slot", default=None, help="只列出这个槽位的记忆")
    sp.set_defaults(func=cmd_as_of)

    sp = sub.add_parser("verify-anchors", help="扫描工作区，检测锚点漂移")
    sp.add_argument("workspace")
    sp.add_argument("--namespace", default="default")
    sp.set_defaults(func=cmd_verify_anchors)

    sp = sub.add_parser("inspect", help="检视全部记忆版本链")
    sp.add_argument("--namespace", default=None)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("bench", help="运行 ChronoBench-100 四基线评测")
    sp.add_argument("--samples", type=int, default=100,
                    help="样本数（100 或 5 的倍数子集）")
    sp.add_argument("--seed", type=int, default=20261111)
    sp.add_argument("--out", default="reports")
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("visualize", help="生成记忆版本链时间轴网页")
    sp.add_argument("--out", default="visualizer/index.html")
    sp.add_argument("--demo", action="store_true", help="使用内置演示数据")
    sp.set_defaults(func=cmd_visualize)
    return p


def _tolerate_legacy_output_encoding() -> None:
    """Let output such as ``→`` through a stream that cannot encode it.

    On Windows a redirected console stream may still use a legacy code page;
    unencodable characters are then written as escapes instead of raising.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or ""
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding.replace("-", "").lower() != "utf8" and callable(reconfigure):
            reconfigure(errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    _tolerate_legacy_output_encoding()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (AnchorError, TimeOrderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REJECTED
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
