"""The specification documents are checked like code.

The PRD (`docs/requirements/ChronoMem_PRD_v2.0.md`) is the current spec and the
transformation checklist (`docs/plan/TRANSFORMATION_CHECKLIST.md`) turns it into
work items. They are maintained by hand, so nothing stops them from drifting
apart: a requirement that sits in two milestones, a checklist item that names a
requirement that does not exist, a gap that nobody was assigned to close. These
tests read both tables the way a reviewer would.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ("docs/requirements/ChronoMem_PRD_v2.0.md", "docs/plan/TRANSFORMATION_CHECKLIST.md")
PRD, CHECKLIST = ((ROOT / doc).read_text(encoding="utf-8").splitlines() for doc in DOCS)

ID = re.compile(r"^(FR-[A-Z]\d{2}|NFR-[A-Z]\d{2}|OS-\d{2})$")
ITEM = re.compile(r"^C(\d)-(\d{2})$")
RANGE = re.compile(r"^(?:(FR|NFR|OS)-)?([A-Z]?)(\d{2})\s*至\s*(?:(?:FR|NFR|OS)-)?([A-Z]?)(\d{2})$")
FULL = re.compile(r"^(FR|NFR|OS)-([A-Z]?\d{2})$")
PART = re.compile(r"^([A-Z]?\d{2})$")
# FR-A03 is scheduled after v1.0, so it is in no milestone on purpose
OUTSIDE_MILESTONES = {"FR-A03"}


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def expand(text: str, where: str) -> list[str]:
    """The requirement IDs a cell names, ranges included.

    ``FR-W03 至 W05、R03`` means FR-W03, FR-W04, FR-W05, FR-R03. A family
    written once carries over to the IDs that follow it.
    """
    out: list[str] = []
    family: str | None = None
    for token in re.split(r"[、，,；]", text):
        token = token.strip()
        if not token:
            continue
        match = RANGE.match(token)
        if match:
            family = match.group(1) or family
            first, last = match.group(2), match.group(4) or match.group(2)
            assert family and first == last, f"{where}: cannot read the range {token!r}"
            out += [f"{family}-{first}{number:02d}"
                    for number in range(int(match.group(3)), int(match.group(5)) + 1)]
            continue
        match = FULL.match(token)
        if match:
            family = match.group(1)
            out.append(token)
            continue
        match = PART.match(token)
        if match and family:
            out.append(f"{family}-{token}")
    return [name for name in out if ID.match(name)]


def requirements() -> dict[str, list[int]]:
    """requirement ID -> the lines that define it."""
    defined: dict[str, list[int]] = {}
    for number, line in enumerate(PRD, 1):
        row = cells(line)
        if row and ID.match(row[0]):
            defined.setdefault(row[0], []).append(number)
    return defined


def milestones() -> dict[str, list[str]]:
    """requirement ID -> the milestone rows of the PRD that list it."""
    found: dict[str, list[str]] = {}
    for line in PRD:
        row = cells(line)
        if row and re.match(r"^v\d\.\d", row[0]) and len(row) == 5:
            for part in row[3].split("；"):
                for name in expand(part, f"milestone {row[0]}"):
                    found.setdefault(name, []).append(row[0])
    return found


def items() -> dict[str, list[str]]:
    """checklist item ID -> its row."""
    found: dict[str, list[str]] = {}
    for line in CHECKLIST:
        row = cells(line)
        if row and ITEM.match(row[0]):
            found[row[0]] = row
    return found


def coverage() -> dict[str, set[str]]:
    """requirement ID -> the checklist items that close it."""
    matrix: dict[str, set[str]] = {}
    inside = False
    for line in CHECKLIST:
        if line.startswith("## "):
            inside = line.startswith("## 覆盖矩阵")
            continue
        if not inside:
            continue
        row = cells(line)
        if len(row) == 4 and ID.match(row[0]):
            for name, cell in ((row[0], row[1]), (row[2], row[3])):
                if ID.match(name):
                    matrix.setdefault(name, set()).update(re.findall(r"C\d-\d{2}", cell))
    return matrix


def requirement_names(defined: dict[str, list[int]], prefix: str) -> list[str]:
    return sorted(name for name in defined if name.startswith(prefix))


# --------------------------------------------------------------------- #
# the PRD on its own
# --------------------------------------------------------------------- #
def test_requirement_ids_are_unique():
    duplicated = {name: lines for name, lines in requirements().items() if len(lines) > 1}
    assert not duplicated, f"defined on several lines: {duplicated}"


@pytest.mark.parametrize(("prefix", "columns"), [("FR-", 6), ("NFR-", 4), ("OS-", 5)])
def test_requirement_rows_are_complete(prefix, columns):
    """ID, requirement, priority, version, status, acceptance: no empty cell."""
    broken = []
    for line in PRD:
        row = cells(line)
        if (row and row[0].startswith(prefix) and ID.match(row[0])
                and (len(row) != columns or any(not cell for cell in row))):
            broken.append((row[0], len(row)))
    assert not broken, f"rows with a missing or empty cell: {broken}"


# --------------------------------------------------------------------- #
# PRD against itself: every requirement has one home version
# --------------------------------------------------------------------- #
def test_every_functional_requirement_sits_in_exactly_one_milestone():
    scheduled = milestones()
    frs = requirement_names(requirements(), "FR-")
    without = [name for name in frs if name not in scheduled and name not in OUTSIDE_MILESTONES]
    assert not without, f"in no milestone: {without}"
    twice = {name: rows for name, rows in scheduled.items() if len(rows) > 1}
    assert not twice, f"in two milestones: {twice}"


def test_the_version_column_agrees_with_the_milestone_table():
    scheduled = milestones()
    versions = {row[0]: row[3] for row in map(cells, PRD)
                if row and row[0].startswith("FR-") and len(row) == 6}
    wrong = []
    for name, rows in scheduled.items():
        if name not in versions:  # OS-01 to OS-05 are listed for v0.2 too
            continue
        first_version = re.split(r"[（；]", versions[name])[0].strip()
        if first_version not in (rows[0], "持续"):
            wrong.append((name, first_version, rows))
    assert not wrong, wrong


# --------------------------------------------------------------------- #
# the checklist on its own
# --------------------------------------------------------------------- #
def test_checklist_counts_match_its_overview():
    rows = items()
    per_milestone = {m: sum(1 for name in rows if name[1] == m) for m in "012345"}
    overview = {row[0][1]: int(row[2]) for row in map(cells, CHECKLIST)
                if row and re.match(r"^M\d（v", row[0])}
    assert per_milestone == overview, (per_milestone, overview)

    total = re.search(r"共 (\d+) 项", "\n".join(CHECKLIST))
    assert total and int(total.group(1)) == len(rows)


def test_checklist_item_rows_are_complete():
    """ID, item, requirements, current state, acceptance, size: no empty cell."""
    broken = [name for name, row in items().items()
              if len(row) != 6 or not all(row)]
    assert not broken, broken


# --------------------------------------------------------------------- #
# the checklist against the PRD
# --------------------------------------------------------------------- #
def test_every_requirement_an_item_names_is_defined():
    defined = requirements()
    unknown = sorted({name for row in items().values()
                      for name in expand(row[2], f"item {row[0]}")} - set(defined))
    assert not unknown, f"items name requirements the PRD does not define: {unknown}"


def test_item_requirement_column_agrees_with_the_coverage_matrix():
    matrix = coverage()
    wrong = []
    for name, row in items().items():
        named = set(expand(row[2], f"item {name}"))
        credited = {requirement for requirement, items_ in matrix.items() if name in items_}
        if named != credited or not named:
            wrong.append((name, sorted(named - credited), sorted(credited - named)))
    assert not wrong, ("item, named but not credited, credited but not named", wrong)


def test_every_requirement_and_every_item_is_in_the_coverage_matrix():
    matrix = coverage()
    defined = requirements()
    missing = sorted(set(defined) - set(matrix))
    assert not missing, f"requirements no item closes: {missing}"
    unknown = sorted(set(matrix) - set(defined))
    assert not unknown, f"matrix names requirements the PRD does not define: {unknown}"
    orphans = sorted(set(items()) - {name for names in matrix.values() for name in names})
    assert not orphans, f"items the matrix does not list: {orphans}"
    ghosts = sorted({name for names in matrix.values() for name in names} - set(items()))
    assert not ghosts, f"matrix lists items that do not exist: {ghosts}"


def test_every_gap_has_an_item_assigned_to_it():
    """Whatever the PRD does not call done needs a checklist item: missing,
    partial, or present but defective. So does every non-functional and
    open-source requirement."""
    matrix = coverage()
    status = {row[0]: row[4] for row in map(cells, PRD)
              if row and row[0].startswith("FR-") and len(row) == 6}
    open_gaps = [name for name in requirement_names(requirements(), "FR-")
                 if name not in OUTSIDE_MILESTONES
                 and status[name] != "已有" and not matrix.get(name)]
    assert not open_gaps, [(name, status[name]) for name in open_gaps]

    others = [name for name in requirements() if not name.startswith("FR-")
              and not matrix.get(name)]
    assert not others, others


# --------------------------------------------------------------------- #
# the documents and the sources
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_resolve(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)", text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = target.split("#", 1)[0]
        if not (ROOT / doc).parent.joinpath(path).resolve().exists():
            broken.append(target)
    assert not broken, broken


@pytest.mark.parametrize("doc", DOCS)
def test_tables_and_code_fences_are_balanced(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    in_code, open_rows, unclosed = False, [], 0
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            in_code, unclosed = not in_code, unclosed + 1
        if not in_code and line.startswith("|") and not line.rstrip().endswith("|"):
            open_rows.append(number)
    assert not open_rows, f"table rows that do not end with '|': {open_rows}"
    assert unclosed % 2 == 0, "an odd number of code fences"


def test_prd_section_references_say_which_prd():
    """The archived PRD v1.0 numbers its sections differently from PRD v2.0,
    and both are in the repository. A reference to a section by number has to
    say which document it means, as in ``PRD v2.0 §9.2``."""
    bare = re.compile(r"(?<!v1\.0 )(?<!v2\.0 )PRD " + "§" + r"\d")
    files = [path for folder in ("chronomem", "benchmarks", "tests")
             for path in sorted((ROOT / folder).rglob("*.py"))]
    files += [ROOT / name for name in
              ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md",
               "reports/chronobench_results.md")]
    offending = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if bare.search(line):
                offending.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offending, offending


def test_the_retired_prd_is_marked_as_archived():
    """v1.0 stays in the repository for reference and must not be mistaken
    for the current specification."""
    old = (ROOT / "docs/requirements/ChronoMem_PRD_v1.0.md").read_text(encoding="utf-8")
    assert "已归档" in old.splitlines()[0]
    assert "ChronoMem_PRD_v2.0.md" in "\n".join(old.splitlines()[:12])
    assert not (ROOT / "prd.md").exists()
