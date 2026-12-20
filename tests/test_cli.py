"""End-to-end tests for the CLI and visualizer deliverables."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import chronomem
import pytest
from chronomem import cli, visualizer
from chronomem.cli import build_demo_store, build_parser, main
from chronomem.store import MemoryStore
from chronomem.visualizer import (
    collect_visualization_data,
    embed_json,
    render_visualizer,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def db(tmp_path):
    return str(tmp_path / "cli.db")


def run_cli(argv):
    return main(argv)


def test_add_supersede_retract_flow(db, capsys):
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
                    "--value", '"MySQL"', "--turn", "1"]) == 0
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
                    "--value", '"PostgreSQL"', "--turn", "2"]) == 0
    out = capsys.readouterr().out
    assert "[SUPERSEDE]" in out
    assert run_cli(["--db", db, "retract", "--entity", "user", "--slot", "db",
                    "--turn", "3"]) == 0
    assert "[RETRACT]" in capsys.readouterr().out

    store = MemoryStore(db)
    assert store.get_active("user", "db") is None
    assert store.verify_invariants() == []
    store.close()


def test_merge_partial_via_cli(db, capsys):
    run_cli(["--db", db, "add", "--entity", "svc", "--slot", "cfg",
             "--value", '{"timeout": 5, "retries": 3}', "--turn", "1"])
    run_cli(["--db", db, "add", "--entity", "svc", "--slot", "cfg",
             "--value", '{"timeout": 30}', "--turn", "2"])
    out = capsys.readouterr().out
    assert "[MERGE_PARTIAL]" in out
    assert '"retries": 3' in out.replace(" ", "") or '"retries":3' in out.replace(" ", "")


def test_retrieve_and_as_of_cli(db, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "1"])
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"PostgreSQL"', "--turn", "4"])
    run_cli(["--db", db, "retrieve", "user db", "--entity", "user", "--slot", "db"])
    out = capsys.readouterr().out
    assert "PostgreSQL" in out
    assert "poisoning_ratio: 0.000" in out

    run_cli(["--db", db, "as-of", "2", "user db"])
    assert "MySQL" in capsys.readouterr().out


def test_as_of_without_query_lists_the_whole_snapshot(db, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "1"])
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "lang",
             "--value", '"Python"', "--turn", "1"])
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"PostgreSQL"', "--turn", "4"])
    capsys.readouterr()

    assert run_cli(["--db", db, "as-of", "2"]) == 0
    out = capsys.readouterr().out
    assert 'user/db = "MySQL"' in out
    assert 'user/lang = "Python"' in out
    assert "PostgreSQL" not in out and "empty" not in out

    assert run_cli(["--db", db, "as-of", "0"]) == 0
    assert "empty" in capsys.readouterr().out

    assert run_cli(["--db", db, "as-of", "2", "--entity", "user",
                    "--slot", "lang"]) == 0
    out = capsys.readouterr().out
    assert 'user/lang = "Python"' in out and "user/db" not in out
    assert run_cli(["--db", db, "as-of", "2", "--entity", "nobody"]) == 0
    assert "empty" in capsys.readouterr().out


def test_inspect_cli(db, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "1"])
    run_cli(["--db", db, "inspect"])
    out = capsys.readouterr().out
    assert "[default] user · db" in out
    assert "superseded_by" not in out  # single version, no chain links yet


def test_visualize_demo(tmp_path):
    out = tmp_path / "vis" / "index.html"
    assert run_cli(["visualize", "--demo", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "ChronoMem" in html and "const DATA =" in html
    # embedded data parses as JSON inside the script tag
    payload = html.split("const DATA =", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload)
    assert data["n_atoms"] > 0 and data["lanes"]
    statuses = {v["status"] for lane in data["lanes"] for v in lane["versions"]}
    assert {"active", "stale", "retracted", "anchor_drifted"} <= statuses, \
        "demo data should showcase all four lifecycle states"


def test_build_demo_store_invariants(tmp_path):
    store = build_demo_store(str(tmp_path / "demo.db"), str(tmp_path / "ws"))
    assert store.verify_invariants() == []
    active = [a for a in store.all_atoms() if a.status == "active"]
    keys = [(a.namespace, a.entity, a.slot) for a in active]
    assert len(keys) == len(set(keys))
    store.close()


def test_collect_visualization_data_shape(tmp_path):
    store = MemoryStore(str(tmp_path / "x.db"))
    store.insert_atom("u", "s", {"k": 1}, turn_id=2)
    data = collect_visualization_data(store)
    assert data["n_atoms"] == 1
    lane = data["lanes"][0]
    assert lane["key"] == "default · u · s"
    assert lane["versions"][0]["open"] is True
    assert lane["versions"][0]["value"] == {"k": 1}
    store.close()


def _demo_page(tmp_path):
    """A demo store and the path its timeline page is written to."""
    return (build_demo_store(str(tmp_path / "demo.db"), str(tmp_path / "ws")),
            tmp_path / "vis" / "index.html")


def test_timeline_page_is_written_through_a_temporary_file(tmp_path, monkeypatch):
    """The page is written next to its destination and renamed over it, so a
    reader never sees a half-written page and no temporary file stays behind."""
    store, page = _demo_page(tmp_path)
    moves = []
    real_replace = os.replace

    def replace(src, dst):
        moves.append((Path(src), Path(dst), Path(src).read_bytes()))
        return real_replace(src, dst)

    try:
        monkeypatch.setattr(visualizer.os, "replace", replace)
        assert render_visualizer(store, str(page)) == str(page)
    finally:
        store.close()

    ((src, dst, written),) = moves
    assert dst == page and src != page and src.parent == page.parent
    assert written == page.read_bytes()
    assert [entry.name for entry in page.parent.iterdir()] == ["index.html"]


def test_a_temporary_file_that_is_already_there_is_left_alone(tmp_path, monkeypatch):
    """The temporary name is random, but should it ever collide with a file
    that exists, that file is neither overwritten nor removed."""
    store, page = _demo_page(tmp_path)
    monkeypatch.setattr(visualizer.uuid, "uuid4",
                        lambda: SimpleNamespace(hex="deadbeefdeadbeef"))
    tmp = page.with_name(f"{page.name}.{os.getpid()}.deadbeef.tmp")
    page.parent.mkdir(parents=True)
    tmp.write_text("someone else's file", encoding="utf-8")
    try:
        with pytest.raises(FileExistsError):
            render_visualizer(store, str(page))
    finally:
        store.close()
    assert tmp.read_text(encoding="utf-8") == "someone else's file"
    assert not page.exists()


def test_the_timeline_page_in_the_repository_is_what_the_demo_writes(tmp_path):
    """`visualizer/index.html` is a generated file. It must be the output of
    `chronomem visualize --demo`, not a stale copy of an earlier template."""
    tracked = Path(__file__).resolve().parents[1] / "visualizer" / "index.html"
    out = tmp_path / "index.html"
    assert run_cli(["visualize", "--demo", "--out", str(out)]) == 0
    assert out.read_bytes() == tracked.read_bytes(), (
        "the committed page differs from what the demo writes. Regenerate it with "
        "`chronomem visualize --demo`. Line endings are LF in the repository "
        "(.gitattributes); a CRLF copy means the checkout converted them.")


@pytest.mark.parametrize("fails", ["while writing", "at the rename"])
def test_failed_write_leaves_the_previous_page_and_no_leftover(tmp_path, monkeypatch, fails):
    """Whether the disk fills up during the write or the rename fails, the
    page a reader already had stays as it was."""
    store, page = _demo_page(tmp_path)
    try:
        render_visualizer(store, str(page))
        before = page.read_bytes()
        if fails == "at the rename":

            def fail(src, dst):
                raise OSError("disk full")

            monkeypatch.setattr(visualizer.os, "replace", fail)
        else:
            real_open = open

            def open_then_fail(file, mode="r", *args, **kwargs):
                handle = real_open(file, mode, *args, **kwargs)
                if "x" not in mode:
                    return handle

                class Full:
                    def write(self, _text):
                        raise OSError("disk full")

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        handle.close()
                        return False

                return Full()

            monkeypatch.setattr(visualizer, "open", open_then_fail, raising=False)
        with pytest.raises(OSError, match="disk full"):
            render_visualizer(store, str(page))
    finally:
        store.close()
    assert page.read_bytes() == before
    assert [entry.name for entry in page.parent.iterdir()] == ["index.html"]


def test_cli_parser_has_all_subcommands():
    p = build_parser()
    choices = set(p._subparsers._group_actions[0].choices.keys())
    assert {"add", "retract", "retrieve", "as-of", "verify-anchors",
            "inspect", "bench", "visualize"} <= choices


# --------------------------------------------------------------------- #
# exit codes: 0 ok / 1 runtime error / 2 usage / 3 no-op / 4 rejected / 5 invariants
# --------------------------------------------------------------------- #
def test_retract_without_an_active_version_exits_3(db, capsys):
    assert run_cli(["--db", db, "retract", "--entity", "ghost", "--slot", "s"]) == 3
    assert "nothing to retract" in capsys.readouterr().out
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
                    "--value", '"MySQL"', "--turn", "1"]) == 0
    assert run_cli(["--db", db, "retract", "--entity", "user", "--slot", "db",
                    "--turn", "2"]) == 0
    capsys.readouterr()
    assert run_cli(["--db", db, "retract", "--entity", "user", "--slot", "db",
                    "--turn", "3"]) == 3


def test_time_going_backwards_is_rejected_with_exit_4(db, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "5"])
    capsys.readouterr()

    code = run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
                    "--value", '"PostgreSQL"', "--turn", "2"])
    assert code == 4
    assert "turn 2 is earlier than turn 5" in capsys.readouterr().err
    assert run_cli(["--db", db, "retract", "--entity", "user", "--slot", "db",
                    "--turn", "3"]) == 4
    capsys.readouterr()

    store = MemoryStore(db)
    assert store.count() == 1
    assert store.get_active("user", "db").value == "MySQL"
    assert store.verify_invariants() == []
    store.close()
    capsys.readouterr()


def test_usage_and_runtime_errors_exit_2_and_1(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_cli(["no-such-command"])
    assert excinfo.value.code == 2

    missing_dir = tmp_path / "no" / "such" / "dir" / "x.db"
    assert run_cli(["--db", str(missing_dir), "inspect"]) == 1
    assert "error:" in capsys.readouterr().err


def test_strict_turns_invariant_violations_into_exit_5(db, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "5"])
    store = MemoryStore(db)
    with store._transaction() as conn:  # only a writer bypassing the store can do this
        conn.execute("UPDATE memory_atoms SET valid_to_turn = 2")
    store.close()
    capsys.readouterr()

    assert run_cli(["--db", db, "inspect"]) == 0
    assert "invariant violations: ['atom 1: active but valid_to_turn=2'" \
        in capsys.readouterr().out
    for argv in (["inspect"], ["retrieve", "user db"],
                 ["add", "--entity", "x", "--slot", "y", "--value", "1", "--turn", "6"]):
        assert run_cli(["--db", db, "--strict", *argv]) == 5
        capsys.readouterr()
    assert run_cli(["--db", db, "retrieve", "user db"]) == 0


# --------------------------------------------------------------------- #
# anchors through the command line
# --------------------------------------------------------------------- #
def test_unusable_anchor_is_rejected_before_anything_is_written(tmp_path, capsys):
    db = str(tmp_path / "cli.db")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "outside.txt").write_text("x", encoding="utf-8")
    for anchor in ("missing.yaml", "../outside.txt", str(tmp_path / "outside.txt")):
        code = run_cli(["--db", db, "add", "--entity", "proj", "--slot", "cfg",
                        "--value", "v", "--turn", "1", "--anchor", anchor,
                        "--workspace", str(workspace)])
        assert code == 4, anchor
        assert "error:" in capsys.readouterr().err
    assert not os.path.exists(db)  # a rejected request leaves no database behind


def test_verify_anchors_reports_drift_unknown_and_restore(tmp_path, capsys):
    db = str(tmp_path / "cli.db")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = workspace / "svc.py"
    original = "class Svc:\n    def run(self):\n        return 1\n"
    source.write_text(original, encoding="utf-8")
    add = ["--db", db, "add", "--entity", "proj", "--slot", "entry", "--turn", "1",
           "--value", '{"entry": "Svc.run"}', "--anchor", "svc.py::Svc.run",
           "--workspace", str(workspace)]
    assert run_cli(add) == 0
    store = MemoryStore(db)
    atom = store.get_active("proj", "entry")
    # SHA256 over the source segment of the method, exactly as stored
    assert atom.anchor_sha256 == hashlib.sha256(
        b'def run(self):\n        return 1').hexdigest()
    store.close()
    verify = ["--db", db, "verify-anchors", str(workspace)]

    source.write_text("class Svc:\n    def run(self, x\n", encoding="utf-8")
    assert run_cli(verify) == 0
    assert "[UNKNOWN] atom #1 ← svc.py::Svc.run (source_unparsable)" \
        in capsys.readouterr().out

    source.write_text("class Svc:\n    def walk(self):\n        return 1\n",
                      encoding="utf-8")
    assert run_cli(verify) == 0
    assert "[DRIFTED] atom #1 ← svc.py::Svc.run (symbol_missing)" \
        in capsys.readouterr().out

    source.write_text(original, encoding="utf-8")
    assert run_cli(verify) == 0
    assert "[OK     ] atom #2 ← svc.py::Svc.run (anchor_restored)" \
        in capsys.readouterr().out
    store = MemoryStore(db)
    assert [a.status for a in store.versions("proj", "entry")] == [
        "anchor_drifted", "active"]
    assert store.verify_invariants() == []
    store.close()


# --------------------------------------------------------------------- #
# the visualizer embeds untrusted memory values into a <script> block
# --------------------------------------------------------------------- #
def test_embed_json_keeps_script_breakers_out_of_the_markup():
    payload = '</script><script>alert("x")</script>\u2028\u2029 & <b>'
    encoded = embed_json({"v": payload})
    assert json.loads(encoded) == {"v": payload}       # still the same text
    assert "<" not in encoded and "&" not in encoded
    assert "\u2028" not in encoded and "\u2029" not in encoded


def test_visualizer_escapes_values_that_could_break_the_page(tmp_path):
    payload = '</script><script>alert("x")</script>\u2028'
    db = str(tmp_path / "x.db")
    store = MemoryStore(db)
    store.insert_atom("user", "note", payload, turn_id=1, source_turn_id="</script>")
    store.close()
    out = tmp_path / "vis" / "index.html"

    assert run_cli(["--db", db, "visualize", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count("</script>") == 1                 # only the template's own
    data_block = html.split("const DATA =", 1)[1].split(";\n", 1)[0]
    assert "\u2028" not in html and "<b>" not in data_block
    data = json.loads(data_block)
    assert data["lanes"][0]["versions"][0]["value"] == payload


# --------------------------------------------------------------------- #
# the benchmark harness
# --------------------------------------------------------------------- #
def test_bench_writes_its_reports_where_asked(tmp_path, capsys):
    out = tmp_path / "reports"
    assert run_cli(["bench", "--samples", "5", "--out", str(out)]) == 0
    assert "running subset benchmark: 5 samples" in capsys.readouterr().out
    report = (out / "chronobench_results.md").read_text(encoding="utf-8")
    assert "- 数据集：5 组" in report
    assert json.loads((out / "chronobench_results.json").read_text(encoding="utf-8"))[
        "dataset"]["samples"] == 5


def test_bench_explains_when_the_harness_is_not_installed(monkeypatch, tmp_path, capsys):
    """The harness ships with the repository, not with the installed package."""
    for module in ("benchmarks", "benchmarks.dataset", "benchmarks.report",
                   "benchmarks.runner"):
        monkeypatch.setitem(sys.modules, module, None)
    # nowhere to look: what a wheel install looks like
    monkeypatch.setattr(cli, "_harness_roots", lambda: [tmp_path / "site", tmp_path])
    assert run_cli(["bench", "--out", str(tmp_path / "out")]) == 1
    assert "ships with the source repository" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


RUN_BENCH = (
    "import sys; from chronomem.cli import main; "
    "sys.exit(main(['bench', '--samples', '5', '--out', sys.argv[1]]))"
)


def _run_installed(site, cwd, out):
    """Run ``chronomem bench`` in a fresh interpreter that can import only
    what ``site`` holds, started from ``cwd``."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(site)
    return subprocess.run(
        [sys.executable, "-c", RUN_BENCH, str(out)], cwd=cwd, env=env,
        capture_output=True, text=True, encoding="utf-8")


def test_bench_finds_the_harness_of_a_checkout(tmp_path):
    """An editable install exposes only the ``chronomem`` package, so the
    harness is not on the import path. The command looks for it next to the
    package (a checkout, from any working directory) and in the working
    directory, and only gives up when there is neither."""
    root = Path(__file__).resolve().parents[1]
    ignore = shutil.ignore_patterns("__pycache__")
    site, work = tmp_path / "site", tmp_path / "work"
    work.mkdir()

    # what a wheel installs: the package alone
    shutil.copytree(root / "chronomem", site / "chronomem", ignore=ignore)
    done = _run_installed(site, work, tmp_path / "wheel-out")
    assert done.returncode == 1, done.stderr
    assert "ships with the source repository" in done.stderr
    assert not (tmp_path / "wheel-out").exists()

    # a checkout of the harness in the working directory
    shutil.copytree(root / "benchmarks", work / "benchmarks", ignore=ignore)
    done = _run_installed(site, work, tmp_path / "cwd-out")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "cwd-out" / "chronobench_results.md").is_file()

    # the harness next to the package, as in an editable install; the working
    # directory knows nothing about it
    shutil.rmtree(work / "benchmarks")
    shutil.copytree(root / "benchmarks", site / "benchmarks", ignore=ignore)
    done = _run_installed(site, work, tmp_path / "site-out")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "site-out" / "chronobench_results.md").is_file()


def test_output_survives_a_legacy_console_encoding(tmp_path, monkeypatch):
    """A redirected stream with a legacy code page gets escapes, not a crash."""
    run_cli(["--db", str(tmp_path / "x.db"), "add", "--entity", "user", "--slot", "db",
             "--value", '"MySQL"', "--turn", "1"])
    raw = io.BytesIO()
    legacy = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    argv = ["--db", str(tmp_path / "x.db"), "retrieve", "user db"]
    assert main(argv) == 0
    legacy.flush()
    out = raw.getvalue().decode("cp1252")
    assert "MySQL" in out and "turn 1\\u2192\\u221e" in out


def test_a_value_that_is_not_json_is_kept_as_plain_text(db, capsys):
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "name",
                    "--value", "Grove", "--turn", "1"]) == 0
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "prefs",
                    "--value", '{"editor": "neovim"}', "--turn", "1"]) == 0
    store = MemoryStore(db)
    assert store.get_active("user", "name").value == "Grove"
    assert store.get_active("user", "prefs").value == {"editor": "neovim"}
    store.close()


def test_verify_anchors_on_a_store_without_anchors(db, tmp_path, capsys):
    run_cli(["--db", db, "add", "--entity", "user", "--slot", "db", "--value", '"MySQL"',
             "--turn", "1"])
    assert run_cli(["--db", db, "verify-anchors", str(tmp_path)]) == 0
    assert "no active anchor-bound atoms found." in capsys.readouterr().out


def test_a_write_that_produces_no_atom_is_reported_not_celebrated(db, monkeypatch, capsys):
    """The resolver never returns nothing from a write. If it ever did, the
    command must fail instead of printing a success line."""
    nothing = SimpleNamespace(new_atom=None, operation=cli.Resolution.ADD)
    monkeypatch.setattr(cli.ConflictResolver, "write", lambda self, *a, **k: nothing)
    assert run_cli(["--db", db, "add", "--entity", "user", "--slot", "db",
                    "--value", '"MySQL"', "--turn", "1"]) == 1
    assert "internal error: the write produced no atom" in capsys.readouterr().err


def test_bench_full_run_writes_the_published_figures(tmp_path):
    """The command, run in full, reproduces the tracked report. The one
    figure left out depends on the tokenizer that happens to be installed."""
    out = tmp_path / "reports"
    assert run_cli(["bench", "--out", str(out)]) == 0
    written = json.loads((out / "chronobench_results.json").read_text(encoding="utf-8"))
    tracked = json.loads((ROOT / "reports" / "chronobench_results.json")
                         .read_text(encoding="utf-8"))
    for name, figures in tracked["metrics"].items():
        assert {k: v for k, v in figures.items() if "Tokens" not in k} == {
            k: v for k, v in written["metrics"][name].items() if "Tokens" not in k}, name


class _MissingOnce:
    """A meta-path finder that answers the first import with "not found", as
    an editable install does, and stands aside for every later attempt."""

    def __init__(self, prefix: str, *, name: str | None = None) -> None:
        self.prefix, self.given_name, self.blocked = prefix, name, False

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == self.prefix and not self.blocked:
            self.blocked = True
            raise ModuleNotFoundError(name=self.given_name or fullname)
        return


def _forget(monkeypatch, prefix: str) -> None:
    for name in [m for m in sys.modules if m.split(".")[0] == prefix]:
        monkeypatch.delitem(sys.modules, name)


def test_the_harness_is_found_once_its_checkout_is_on_the_path(monkeypatch):
    _forget(monkeypatch, "benchmarks")
    monkeypatch.setattr(sys, "meta_path", [_MissingOnce("benchmarks"), *sys.meta_path])
    monkeypatch.setattr(cli, "_harness_roots", lambda: [ROOT])
    build, run, write = cli._load_harness()
    assert callable(build) and callable(run) and callable(write)
    assert sys.path[0] == str(ROOT)


def test_a_missing_dependency_of_the_harness_is_not_disguised(monkeypatch, tmp_path):
    """Only "there is no harness" is explained away. A harness that cannot
    import one of its own dependencies is a different failure and surfaces as is."""
    _forget(monkeypatch, "benchmarks")
    monkeypatch.setattr(sys, "meta_path",
                        [_MissingOnce("benchmarks", name="some_dependency"),
                         *sys.meta_path])
    args = build_parser().parse_args(["bench", "--out", str(tmp_path)])
    with pytest.raises(ModuleNotFoundError):
        cli.cmd_bench(args)
    assert list(tmp_path.iterdir()) == []


def test_the_harness_is_looked_up_next_to_the_package_and_in_the_working_directory():
    package_root, working_directory = cli._harness_roots()
    assert package_root == Path(cli.__file__).resolve().parent.parent
    assert (package_root / "benchmarks" / "runner.py").is_file()
    assert working_directory == Path.cwd()


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_cli(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"chronomem {chronomem.__version__}"
