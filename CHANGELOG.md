# Changelog

Notable changes to ChronoMem are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - Unreleased

The trustworthy kernel: the timeline of a memory can no longer be bent, the
full-text index can no longer drift from the data, and several processes can
share one database.

### Added

- **Time-axis guard.** A new version of a key may not start before any
  existing version of that key has ended; the store raises `TimeOrderError`
  and writes nothing. The invariant checker reports inverted windows and
  windows that overlap.
- **Store-owned full-text index.** The retrieval text of every atom is
  persisted in `memory_atoms.summary_text` and the index is kept in sync by
  triggers, including for writes that bypass the store. A database written by
  0.1 is upgraded on first open; the index version is recorded in a new
  `meta` table.
- **Single-machine multi-process safety.** Write-ahead logging, a busy timeout
  and a bounded retry when another process holds the write lock; a checkpoint
  on close leaves a self-contained database file.
- **Anchor containment.** An anchor has to resolve inside its workspace:
  absolute paths, `..` segments and symlinks that lead outside are rejected
  before anything is read. Binding needs an existing file or symbol.
- **Anchor re-validation.** A file that cannot be read or parsed is reported as
  `unknown` and the memory keeps its status. When a drifted anchor matches its
  fingerprint again and nothing newer exists for the key, a new active version
  starts; the drifted version keeps its window.
- **Stable command-line exit codes.** `0` success, `1` runtime error, `2` usage
  error, `3` nothing was done, `4` request rejected (time going backwards,
  unusable anchor), `5` invariant violations found with `--strict`.
- `chronomem --strict` turns invariant violations into a failing exit code.
- `chronomem --version`.
- `chronomem as-of <turn>` without a query lists the whole snapshot; `--entity`
  and `--slot` limit the listing to one key.
- A clear error when SQLite has no FTS5 extension, and one on Python 3.10 or
  older at import.
- `MemoryStore.rebuild_fts_index()` to repair an index.
- A crash leaves no half-written state. A process killed in the middle of a
  write is tested with `SIGKILL`: what was committed is still there when the
  database is opened again, the interrupted transaction is not. After a power
  loss the database is consistent too; with the default `synchronous=NORMAL`
  the last commits may be missing.
- The timeline page is written through a temporary file and renamed into
  place. A reader never sees a half-written page, and a write that fails leaves
  the previous page as it was.
- The timeline page and the benchmark report are written with LF line endings
  on every platform. On Windows they used to come out with CRLF.
- `tests/test_docs.py` checks the PRD against the transformation checklist
  and the sources against both: requirement IDs, milestone membership, the
  coverage matrix, relative links, and that a reference to a PRD section says
  which PRD it means.
- The CI coverage gate applies the two floors of NFR-M01: 90% for the core
  package, 85% for everything that is measured.
- `MANIFEST.in`: the source distribution carries the test suite, the benchmark,
  the published report and the documents, so the checks run without a checkout.
- `LICENSE` (MIT), a CI workflow that tests Python 3.11 to 3.15 on Linux, macOS
  and Windows, lint and strict type-check gates, a coverage gate, a release
  workflow that checks the tag against the version and runs the tests on the
  tagged commit before it publishes to PyPI,
  `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` and
  issue and pull-request templates.

### Changed

- The default database path is `chronomem.db` for the library and the command
  line alike (the library used `chronomem.sqlite3`).
- `Retriever.index_atom()` is no longer needed after a write. It now verifies
  that the atom is indexed and rebuilds the index when it is not.
- The Python floor is 3.11.
- The ChronoBench harness is no longer installed into `site-packages`. It
  ships with the repository: `chronomem bench` looks for it next to the
  `chronomem` package, which covers a checkout and an editable install, then
  in the working directory. From an installed package it says so and exits
  with `1`.
- An anchored source file larger than about 8 MiB is reported as `unknown`
  with the reason `source_too_large` and is not parsed; the memory keeps its
  status. File fingerprints are read in chunks, so memory use does not grow
  with the file.
- A slot that is not available raises one notice, not one per version: the
  notice names the most recent version that was retracted or drifted.
  `Retriever.retrieve_as_of()` with a query that has no words lists the
  snapshot, as it does without a query.
- The benchmark report states what it does not measure, and describes each
  baseline as implemented: four rule-based systems, no language model; the
  key is given to every system, so retrieval is not measured; synthetic data;
  "Sliding Window" keeps records and does not summarize; "Naive Vector RAG"
  uses TF-IDF vectors, not an embedding model. Its conclusion is computed from
  the figures and compares ChronoMem with the best baseline on each metric.
- The baseline called "Rolling Summary" is now "Sliding Window": it keeps
  the records of the last three sessions and never summarizes anything.
- Package metadata: SPDX license expression, author, project URLs, classifiers
  and the optional dependencies `dev` and `eval`.

### Fixed

- The benchmark put the authoritative atom into ChronoMem's context twice,
  because a key triple was compared against key pairs. ChronoMem's audited
  context shrank from 120 to 60 items and its average from 13.06 to 7.44
  tokens per query. No accuracy figure changed at the precision the report
  shows.
- `chronomem as-of <turn>` without a query always printed `empty`.
- After a retracted or drifted slot had been written or bound again, retrieval
  still reported that the slot could not be answered.
- Writing a key at an earlier turn than an existing version was accepted and
  produced an inverted validity window.
- `chronomem retract` exited with `0` when there was nothing to retract.
- Binding a memory to a file that does not exist succeeded with an empty
  fingerprint, and the first scan then reported drift.
- A read error on an anchored file was treated as drift, which is final.
- The invariant checker did not report a version that starts inside an active
  window, nor an overlap hidden behind a shorter window. It now compares each
  version with the window that reaches furthest.
- Retrieval that named a key with `--entity` and `--slot` still raised notices
  about other keys.
- A benchmark average could differ in its last digit between Python versions,
  because `sum()` of floats changed in Python 3.12. Averages now use an exact
  sum, so the published figures are the same on every supported version.
- The timeline page embedded memory values without escaping, so a value could
  end the script element.
- Database connections leaked when a command failed or when opening a store
  failed half-way.
- A benchmark report written for a subset named the sample count and seed of
  the full run, and a hard-coded test count.
- `write_reports()` failed for a subset of samples that lacks one of the five
  categories.
- The quick start in the README did not run as written: the visualizer was
  called with `--db` after the subcommand, a partial merge was shown without a
  full value to merge into, and an anchor was bound to a file that did not
  exist. Every command in the README is now run by a test.

## [0.1.0] - 2026-11-11

First public version.

- MVCC store on SQLite with one active version per key, enforced by a partial
  unique index.
- Four-state conflict resolution: add, supersede, partial merge, retract.
- File and AST-symbol fingerprint anchors with drift detection.
- Hybrid retrieval (full-text, key match, token overlap) with time travel.
- ChronoBench-100 with three rule-based baselines.
- Command line and timeline visualizer.

[Unreleased]: https://github.com/Grove-ovo/chronomem/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Grove-ovo/chronomem/compare/63ca202...v0.2.0
[0.1.0]: https://github.com/Grove-ovo/chronomem/compare/d8a3575...63ca202
