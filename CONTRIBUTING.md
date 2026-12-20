# Contributing to ChronoMem

Thank you for considering a contribution. Issues and pull requests in Chinese
or English are both welcome.

## What counts

ChronoMem is a long-term memory engine for AI agents. Its value is that an
agent can trust what it remembers: what is currently true, what used to be
true, and which memory not to use. A change that makes the engine return a
retracted or superseded memory, or that lets an anchor read outside its
workspace, is a defect even when every test passes.

The product requirements, including what is planned for each milestone, are in
[`docs/requirements/ChronoMem_PRD_v2.0.md`](docs/requirements/ChronoMem_PRD_v2.0.md).
Please open an issue before a large change, so the design can be discussed
first.

## Setting up

You need Python 3.11 or newer. Its SQLite build has to include the FTS5
extension, which the official builds do.

```bash
git clone https://github.com/Grove-ovo/chronomem.git
cd chronomem
python -m pip install -e ".[dev]"
```

`[dev]` adds the tools the checks need. `[eval]` adds `tiktoken`, which the
benchmark uses to count tokens; a report has to name its tokenizer, so install
it when you intend to compare token figures.

`.python-version` names the interpreter the checkout is developed on, so
`uv venv && uv pip install -e ".[dev]"` picks a suitable one. If your default
`python` is older than 3.11, importing `chronomem` says so.

## Before you open a pull request

Run the same checks as the continuous integration:

```bash
pytest                                   # tests, with a leak check for connections
pytest --cov=chronomem --cov=benchmarks  # the same, against the coverage floor
ruff check .
mypy
```

A pull request should:

- add or change a test for every behaviour it adds or changes. A regression
  test reproduces the defect first and fails without the fix;
- keep `mypy` clean under strict mode and `ruff check` clean;
- close every `MemoryStore` and every `sqlite3` connection a test opens. The
  suite fails a test that leaves one open;
- update `CHANGELOG.md` under *Unreleased* for a change a user can notice;
- keep the public interface stable, or say in the pull request why it cannot
  be. The interface is what `chronomem/__init__.py`, `chronomem.store`,
  `chronomem.resolver`, `chronomem.retriever`, `chronomem.anchor_watcher` and
  the command line expose.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/),
for example `feat(retriever): rank expired versions in time travel`.

## Where things are

| Path | Content |
| --- | --- |
| `chronomem/store.py` | the MVCC store, the time-axis guard, the full-text index |
| `chronomem/resolver.py` | the four-state write path |
| `chronomem/retriever.py` | current-state retrieval and time travel |
| `chronomem/anchor_watcher.py` | workspace containment and drift detection |
| `chronomem/cli.py` | the command line and its exit codes |
| `benchmarks/` | ChronoBench-100, the rule-based baselines and the report |
| `tests/` | unit tests; `tests/test_readme.py` runs the commands in the README |
| `docs/requirements/`, `docs/plan/` | the PRD and the transformation checklist |

`tests/test_docs.py` keeps the two documents consistent with each other:
requirement IDs, milestone membership and the coverage matrix. A change to
either document runs through it with the rest of the suite.

The benchmark compares four rule-based systems on a fixed dataset. It isolates
memory management, and says nothing about how well a model extracts memories
or about retrieval quality, because every system is given the key of the
answer. A change to retrieval should keep the published figures reproducible:
`tests/test_bench.py` compares a full run with `reports/chronobench_results.json`.
If a figure must change, regenerate the report with `chronomem bench` and
explain why in the pull request.

## Reporting a security problem

Please follow [`SECURITY.md`](SECURITY.md) instead of opening a public issue.
