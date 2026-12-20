"""What the project promises about the package itself (PRD FR-O05, FR-O06)."""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import chronomem
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    tomllib = pytest.importorskip("tomllib")  # standard library since 3.11
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_version_is_the_same_everywhere():
    version = chronomem.__version__
    assert version == _pyproject()["project"]["version"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{version}]" in changelog


def test_the_license_is_declared_consistently():
    project = _pyproject()["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert not [c for c in project["classifiers"] if c.startswith("License ::")], (
        "license classifiers are superseded by the SPDX expression")


def test_the_core_has_no_third_party_dependency():
    assert _pyproject()["project"]["dependencies"] == []


def test_the_distribution_contains_the_chronomem_package_only():
    """The wheel carries ``chronomem`` and nothing else (FR-O06): no module
    at the top level of site-packages, and no other package. The benchmark
    harness and the tests stay in the repository. What a built wheel really
    contains is checked on every build in `.github/workflows/ci.yml`."""
    setuptools_config = _pyproject()["tool"]["setuptools"]
    assert setuptools_config["packages"]["find"]["include"] == ["chronomem*"]
    assert "py-modules" not in setuptools_config
    assert not setuptools_config["packages"]["find"].get("exclude")


def test_the_console_script_is_declared():
    assert _pyproject()["project"]["scripts"] == {"chronomem": "chronomem.cli:main"}


def test_the_declared_python_versions_agree():
    """The floor, the classifiers and the interpreter of the checkout name
    the same set of versions."""
    import re

    project = _pyproject()["project"]
    floor = re.search(r">=(\d+\.\d+)", project["requires-python"]).group(1)
    prefix = "Programming Language :: Python :: "
    classified = sorted((c[len(prefix):] for c in project["classifiers"]
                         if c.startswith(prefix + "3.")), key=float)
    assert classified[0] == floor
    checkout = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert checkout in classified


def test_the_installed_package_declares_no_core_dependency():
    try:
        requires = importlib.metadata.requires("chronomem")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("chronomem is not installed in this interpreter")
    core = [r for r in (requires or []) if "extra ==" not in r]
    assert core == []


def test_python_floor_matches_the_readme():
    import re

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    floor = re.search(r'requires-python = ">=(3\.\d+)"',
                      (ROOT / "pyproject.toml").read_text(encoding="utf-8")).group(1)
    assert floor in readme, f"the README should name the supported Python floor {floor}"


def test_an_interpreter_below_the_floor_is_told_so(monkeypatch):
    """On 3.10 the import used to fail deep inside a submodule with
    "module 'enum' has no attribute 'StrEnum'"."""
    import importlib
    import re

    monkeypatch.setattr(sys, "version_info", (3, 10, 11, "final", 0))
    try:
        with pytest.raises(ImportError, match=re.escape(
                "needs Python 3.11 or newer; this interpreter is Python 3.10.11")):
            importlib.reload(chronomem)
    finally:
        monkeypatch.undo()
        importlib.reload(chronomem)
    assert chronomem.__version__ == _pyproject()["project"]["version"]
