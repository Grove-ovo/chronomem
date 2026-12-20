"""The README is part of the contract (PRD FR-I05, OS-05).

Every command on the page is run, in order, in one empty directory. A ```text
block that directly follows a ```bash block is what the last command of that
block prints, where a line consisting of ``...`` stands for any number of
lines. A trailing ``# 退出码 N`` comment states an exit code other than 0.
A ```python block is executed where the commands left off.
"""

from __future__ import annotations

import io
import json
import re
import shlex
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from chronomem.cli import main

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPORT = ROOT / "reports" / "chronobench_results.json"

FENCE = re.compile(r"^```(\w*)\s*$")
EXIT_NOTE = re.compile(r"#\s*退出码\s*(\d+)")
# commands that belong to a developer's own environment; each is exercised by
# this suite or by continuous integration
NOT_RUN_HERE = {"pip", "pytest", "ruff", "mypy"}

Block = tuple[str, str, int]  # info string, body, 1-based line number
Command = tuple[list[str], int, int]  # argv, expected exit code, line offset


def fenced_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opened = FENCE.match(lines[i])
        if opened is None:
            i += 1
            continue
        body: list[str] = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith("```"):
            body.append(lines[j])
            j += 1
        assert j < len(lines), f"README line {i + 1}: a code fence is never closed"
        blocks.append((opened.group(1), "\n".join(body), i + 1))
        i = j + 1
    return blocks


def commands_of(body: str) -> list[Command]:
    """The commands of a bash block. shlex keeps a ``#`` inside quotes and
    drops the rest of the line otherwise."""
    out: list[Command] = []
    for offset, line in enumerate(body.split("\n"), start=1):
        assert not line.rstrip().endswith("\\"), "line continuations are not supported"
        lexer = shlex.shlex(line, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = "#"
        argv = list(lexer)
        if argv:
            note = EXIT_NOTE.search(line)
            out.append((argv, int(note.group(1)) if note else 0, offset))
    return out


def same_output(sample: str, actual: str) -> bool:
    """Whether the output a command printed is the output the README shows.

    The README shows paths as a Unix shell prints them. Windows prints the
    same path with backslashes, so separators are not part of the comparison.
    """
    sample = sample.replace("\\", "/")
    actual = actual.replace("\\", "/")
    expected = sample.strip().split("\n")
    got = actual.strip().split("\n") if actual.strip() else []
    j = 0
    for i, line in enumerate(expected):
        if line == "...":
            following = expected[i + 1:]
            if not following:
                return True
            while j < len(got) and got[j] != following[0]:
                j += 1
            continue
        if j >= len(got) or got[j] != line:
            return False
        j += 1
    return j == len(got)


class ReadmeRun:
    """Runs the commands of the README one after another, in one directory."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.output: str | None = None
        self.n_commands = 0

    def run(self, argv: list[str]) -> int:
        if argv[0] not in ("chronomem", "python"):
            raise AssertionError(f"the README uses a command this test cannot run: {argv}")
        self.n_commands += 1
        if argv[0] == "chronomem":
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    code: object = main(argv[1:])
                except SystemExit as exc:
                    code = exc.code
            self.output = out.getvalue() + err.getvalue()
            return int(code)  # type: ignore[arg-type]
        done = subprocess.run([sys.executable, *argv[1:]], cwd=self.cwd,
                              capture_output=True, text=True)
        self.output = done.stdout + done.stderr
        return done.returncode


def test_path_separators_do_not_count_but_everything_else_does():
    shown = "visualizer written: visualizer/index.html (9 atoms embedded)"
    assert same_output(shown, shown)
    assert same_output(shown, "visualizer written: visualizer\\index.html (9 atoms embedded)")
    assert not same_output(shown, shown.replace("9 atoms", "8 atoms"))
    assert not same_output(shown, "")


def readme_text() -> str:
    return README.read_text(encoding="utf-8")


def test_every_command_runs_and_every_shown_output_is_what_it_prints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = ReadmeRun(tmp_path)
    problems: list[str] = []
    shown_outputs = 0
    blocks = fenced_blocks(readme_text())

    for index, (info, body, line) in enumerate(blocks):
        previous = blocks[index - 1] if index else None
        if info == "bash":
            commands = commands_of(body)
            assert commands, f"README line {line}: empty bash block"
            run.output = None
            for argv, expected, offset in commands:
                if argv[0] in NOT_RUN_HERE:
                    continue
                code = run.run(argv)
                if code != expected:
                    problems.append(
                        f"README line {line + offset}: `{shlex.join(argv)}` exited with {code}; "
                        f"the README states {expected}")
        elif info == "text" and previous is not None and previous[0] == "bash":
            shown_outputs += 1
            assert run.output is not None, f"README line {line}: output shown for nothing"
            if not same_output(body, run.output):
                problems.append(
                    f"README line {line}: the shown output differs from what the command "
                    f"prints.\n--- README ---\n{body}\n--- actual ---\n{run.output}")
        elif info == "python":
            exec(compile(body, f"README.md line {line}", "exec"), {"__name__": "__readme__"})

    assert not problems, "\n\n".join(problems)
    # the page really is exercised, not merely parsed
    assert run.n_commands >= 20, run.n_commands
    assert shown_outputs >= 14, shown_outputs


def test_links_work_on_github_and_on_the_package_page():
    """The README is also the package description on PyPI, where a relative
    link points at pypi.org and is broken. So every link is absolute, and the
    ones into this repository name a file that is in it."""
    text = readme_text()
    targets = re.findall(r"\]\(([^)\s]+)\)", text)
    relative = [t for t in targets if not t.startswith(("http://", "https://", "#"))]
    assert not relative, f"relative links are broken on the package page: {relative}"

    into_repo = re.compile(r"https://github\.com/Grove-ovo/chronomem/(?:blob|tree)/main/(.+)")
    missing = [path for path in into_repo.findall("\n".join(targets))
               if not (ROOT / path.split("#")[0]).exists()]
    assert not missing, f"the README links to files that are not in the repository: {missing}"


def test_the_result_table_is_the_published_report():
    metrics = json.loads(REPORT.read_text(encoding="utf-8"))["metrics"]
    rows = {}
    for line in readme_text().split("\n"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[0].strip("*") in metrics:
            rows[cells[0].strip("*")] = [c.strip("*") for c in cells[1:]]
    assert set(rows) == set(metrics), "the README table and the report name different systems"
    ratios = ["Temporal_State_Acc", "Stale_Poisoning_Rate", "Slot_Merge_F1",
              "Abstention_Acc", "As_Of_Acc"]
    for system, cells in rows.items():
        values = metrics[system]
        assert cells == ([f"{values[k] * 100:.1f}%" for k in ratios]
                         + [f"{values['Avg_Context_Tokens_Per_Query']:.0f}"]), system


def test_statements_that_were_false_before_stay_gone():
    text = readme_text()
    assert not re.search(r"\d+\s*(项单元测试|项单测|项测试|passed)", text), \
        "the README states a test count; it goes stale with every commit"
    assert "检索前自动扫描" not in text
    assert "`retrieve` 不会校验锚点" in text, \
        "the README has to say that retrieval does not verify anchors"
