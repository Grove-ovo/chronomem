"""Unit tests for code and AST anchor drift detection (PRD v2.0, FR-A01 and FR-A02)."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest
from chronomem import anchor_watcher
from chronomem.anchor_watcher import (
    VERDICT_DRIFTED,
    VERDICT_OK,
    VERDICT_UNKNOWN,
    AnchorError,
    AnchorVerdict,
    AnchorWatcher,
    compute_anchor_fingerprint,
    compute_file_sha256,
    compute_symbol_fingerprint,
    fingerprint_status,
    parse_anchor,
    resolve_anchor,
)
from chronomem.store import MemoryStore


@pytest.fixture()
def workspace(tmp_path):
    """A small fake repo: payment service + a yaml config."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        '        """Refund an amount."""\n'
        "        return amount * -1\n"
        "\n"
        "def legacy_hook():\n"
        "    return None\n",
        encoding="utf-8",
    )
    (root / "config.yaml").write_text("timeout: 5\nretries: 3\n", encoding="utf-8")
    return root


@pytest.fixture()
def watcher(tmp_path):
    store = MemoryStore(str(tmp_path / "mem.sqlite3"))
    yield AnchorWatcher(store)
    store.close()


# --------------------------------------------------------------------- #
# fingerprint helpers
# --------------------------------------------------------------------- #
def test_parse_anchor_variants():
    assert parse_anchor("src/payment.py::RefundService.process") == (
        "src/payment.py", "RefundService.process"
    )
    assert parse_anchor("config.yaml") == ("config.yaml", None)
    # the split always takes the first separator, whatever follows
    assert parse_anchor("weird::name::.py::") == ("weird", "name::.py::")
    assert parse_anchor("a.py::") == ("a.py", None)


def test_file_fingerprint_matches_hashlib(workspace):
    fp = compute_anchor_fingerprint(workspace, "config.yaml")
    expected = hashlib.sha256((workspace / "config.yaml").read_bytes()).hexdigest()
    assert fp == expected == compute_file_sha256(workspace / "config.yaml")


def test_symbol_fingerprint_tracks_body_changes(workspace):
    fp1 = compute_symbol_fingerprint(workspace / "src" / "payment.py",
                                     "RefundService.process")
    assert fp1 is not None
    # edit the method body (docstring changes)
    (workspace / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        '        """Refund an amount, at most once."""\n'
        "        return -amount\n",
        encoding="utf-8",
    )
    fp2 = compute_symbol_fingerprint(workspace / "src" / "payment.py",
                                     "RefundService.process")
    assert fp2 != fp1


def test_symbol_fingerprint_missing_symbol_is_none(workspace):
    assert compute_symbol_fingerprint(workspace / "src" / "payment.py",
                                      "RefundService.missing") is None
    assert compute_symbol_fingerprint(workspace / "src" / "payment.py",
                                      "NoSuchClass.process") is None


def test_nested_qualname_lookup(tmp_path):
    f = tmp_path / "nested.py"
    f.write_text(
        "class Outer:\n"
        "    class Inner:\n"
        "        def run(self):\n"
        "            return 42\n",
        encoding="utf-8",
    )
    assert compute_symbol_fingerprint(f, "Outer.Inner.run") is not None
    assert compute_symbol_fingerprint(f, "Outer.Inner.missing") is None


def test_async_function_lookup(tmp_path):
    f = tmp_path / "async_mod.py"
    f.write_text("async def fetch():\n    return 1\n", encoding="utf-8")
    assert compute_symbol_fingerprint(f, "fetch") is not None


# --------------------------------------------------------------------- #
# bind + verify lifecycle
# --------------------------------------------------------------------- #
def test_bind_persists_fingerprint(watcher, workspace):
    atom = watcher.bind("proj", "refund_api", "src/payment.py::RefundService.process",
                        turn_id=1, anchor_path="src/payment.py::RefundService.process",
                        workspace_root=workspace)
    assert atom.anchor_sha256 is not None
    assert atom.anchor_path == "src/payment.py::RefundService.process"
    assert atom.status == "active"


def test_unchanged_anchor_stays_active(watcher, workspace):
    atom = watcher.bind("proj", "config", "yaml config content", turn_id=1,
                        anchor_path="config.yaml", workspace_root=workspace)
    verdicts = watcher.verify_anchors(workspace)
    assert verdicts[0].verdict == VERDICT_OK
    assert watcher.store.get_atom(atom.atom_id).status == "active"


def test_file_deletion_marks_drifted(watcher, workspace):
    atom = watcher.bind("proj", "config", "yaml config content", turn_id=1,
                        anchor_path="config.yaml", workspace_root=workspace)
    (workspace / "config.yaml").unlink()
    verdicts = watcher.verify_anchors(workspace)
    assert verdicts[0].verdict == VERDICT_DRIFTED
    assert verdicts[0].reason == "file_deleted"
    assert watcher.store.get_atom(atom.atom_id).status == "anchor_drifted"
    assert watcher.store.get_atom(atom.atom_id).valid_to_turn is not None
    assert watcher.store.verify_invariants() == []


def test_symbol_rename_marks_symbol_missing(watcher, workspace):
    atom = watcher.bind("proj", "refund_api", {"entry": "RefundService.process"},
                        turn_id=1,
                        anchor_path="src/payment.py::RefundService.process",
                        workspace_root=workspace)
    # refactor: rename the method
    (workspace / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def execute(self, amount):\n"
        "        return amount * -1\n",
        encoding="utf-8",
    )
    verdicts = watcher.verify_anchors(workspace)
    assert verdicts[0].verdict == VERDICT_DRIFTED
    assert verdicts[0].reason == "symbol_missing"
    assert watcher.store.get_atom(atom.atom_id).status == "anchor_drifted"


def test_content_change_marks_drifted(watcher, workspace):
    atom = watcher.bind("proj", "refund_api", {"entry": "RefundService.process"},
                        turn_id=1,
                        anchor_path="src/payment.py::RefundService.process",
                        workspace_root=workspace)
    (workspace / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        "        return -abs(amount)\n",
        encoding="utf-8",
    )
    verdicts = watcher.verify_anchors(workspace)
    assert verdicts[0].verdict == VERDICT_DRIFTED
    assert verdicts[0].reason == "content_changed"
    assert watcher.store.get_atom(atom.atom_id).status == "anchor_drifted"
    assert watcher.store.verify_invariants() == []


def test_unrelated_file_edit_does_not_drift_symbol(watcher, workspace):
    watcher.bind("proj", "refund_api", {"entry": "RefundService.process"}, turn_id=1,
                 anchor_path="src/payment.py::RefundService.process",
                 workspace_root=workspace)
    # only legacy_hook changes; RefundService.process stays byte-identical
    (workspace / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        '        """Refund an amount."""\n'
        "        return amount * -1\n"
        "\n"
        "def legacy_hook():\n"
        "    raise RuntimeError('gone')\n",
        encoding="utf-8",
    )
    verdicts = watcher.verify_anchors(workspace)
    assert verdicts[0].verdict == VERDICT_OK
    assert watcher.store.get_atom(watcher.store.all_atoms()[0].atom_id).status == "active"


def test_verify_only_touches_active_anchored_atoms(watcher, workspace):
    plain = watcher.store.insert_atom("proj", "plain", "no anchor", turn_id=1)
    atom = watcher.bind("proj", "config", "cfg", turn_id=1, anchor_path="config.yaml",
                        workspace_root=workspace)
    (workspace / "config.yaml").unlink()
    watcher.verify_anchors(workspace)
    assert watcher.store.get_atom(plain.atom_id).status == "active"  # untouched
    assert watcher.store.get_atom(atom.atom_id).status == "anchor_drifted"


def test_second_verify_run_is_stable(watcher, workspace):
    watcher.bind("proj", "config", "cfg", turn_id=1, anchor_path="config.yaml",
                 workspace_root=workspace)
    (workspace / "config.yaml").unlink()
    watcher.verify_anchors(workspace)
    verdicts2 = watcher.verify_anchors(workspace)
    assert verdicts2 == []  # already drifted -> no longer active -> skipped
    assert watcher.store.verify_invariants() == []


def test_supersede_resets_anchor_and_watch_revalidates(watcher, workspace):
    atom1 = watcher.bind("proj", "hook", "v1", turn_id=1,
                         anchor_path="src/payment.py::legacy_hook",
                         workspace_root=workspace)
    watcher.store.supersede(
        "proj", "hook", "v2", turn_id=2,
        anchor_path="src/payment.py::legacy_hook",
        anchor_sha256=compute_anchor_fingerprint(workspace, "src/payment.py::legacy_hook"),
    )
    # delete legacy_hook entirely
    (workspace / "src" / "payment.py").write_text(
        "class RefundService:\n"
        "    def process(self, amount):\n"
        "        return amount * -1\n",
        encoding="utf-8",
    )
    verdicts = watcher.verify_anchors(workspace)
    assert [v.verdict for v in verdicts] == [VERDICT_DRIFTED]
    assert watcher.store.get_atom(atom1.atom_id).status == "stale"  # history untouched
    assert watcher.store.verify_invariants() == []


# --------------------------------------------------------------------- #
# workspace containment: an anchor may only point inside its workspace
# --------------------------------------------------------------------- #
def test_anchor_paths_must_stay_inside_the_workspace(watcher, workspace, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("do not index me", encoding="utf-8")
    try:
        (workspace / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):  # needs a privilege on Windows
        pytest.skip("this platform does not allow creating symlinks")
    for spec, reason in (
        ("/etc/passwd", "must be relative to the workspace"),
        ("../outside.txt", "outside the workspace"),
        ("src/../../outside.txt", "outside the workspace"),
        ("link.txt", "outside the workspace"),  # a symlink pointing out
        ("", "must be relative to the workspace"),
    ):
        with pytest.raises(AnchorError, match=reason) as excinfo:
            resolve_anchor(workspace, spec)
        assert excinfo.value.anchor_path == spec
        with pytest.raises(AnchorError):
            compute_anchor_fingerprint(workspace, spec)
        with pytest.raises(AnchorError):
            watcher.bind("proj", "cfg", "v", 1, spec, workspace)
    assert watcher.store.count() == 0
    # the same relative paths are fine from a workspace that contains them
    assert resolve_anchor(tmp_path, "outside.txt") == (outside.resolve(), None)


def test_bind_needs_an_existing_file_or_symbol(watcher, workspace):
    for spec, reason in (
        ("missing.yaml", "file_missing"),
        ("src/missing.py::A.b", "file_missing"),
        ("config.yaml::NoSuch.symbol", "symbol_missing"),
    ):
        assert fingerprint_status(workspace, spec) == (None, reason)
        with pytest.raises(AnchorError) as excinfo:
            watcher.bind("proj", "cfg", "v", 1, spec, workspace)
        assert excinfo.value.reason.startswith("no fingerprint can be taken")
    assert watcher.store.count() == 0


def test_anchor_resolving_outside_the_workspace_is_unknown_at_verify_time(
        watcher, workspace):
    """A path stored by a writer that bypassed ``bind`` must not be read."""
    atom = watcher.store.insert_atom(
        "proj", "cfg", "v", turn_id=1, anchor_path="../outside.yaml")
    (verdict,) = watcher.verify_anchors(workspace)
    assert (verdict.verdict, verdict.reason) == (
        VERDICT_UNKNOWN, "the path resolves outside the workspace")
    assert watcher.store.get_atom(atom.atom_id).status == "active"


# --------------------------------------------------------------------- #
# a read error is not drift
# --------------------------------------------------------------------- #
def test_unparsable_source_is_unknown_not_drift(watcher, workspace):
    atom = watcher.bind("proj", "refund_api", "v", turn_id=1,
                        anchor_path="src/payment.py::RefundService.process",
                        workspace_root=workspace)
    source = workspace / "src" / "payment.py"
    good = source.read_text(encoding="utf-8")
    source.write_text("class RefundService:\n    def process(self, amount:\n",
                      encoding="utf-8")  # a half-applied edit
    (verdict,) = watcher.verify_anchors(workspace)
    assert (verdict.verdict, verdict.reason) == (VERDICT_UNKNOWN, "source_unparsable")
    assert watcher.store.get_atom(atom.atom_id).status == "active"
    source.write_text(good, encoding="utf-8")
    (verdict,) = watcher.verify_anchors(workspace)
    assert verdict.verdict == VERDICT_OK


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="file modes do not block reads on Windows, nor for root",
)
def test_unreadable_file_is_unknown_not_drift(watcher, workspace):
    atom = watcher.bind("proj", "config", "v", turn_id=1,
                        anchor_path="config.yaml", workspace_root=workspace)
    config = workspace / "config.yaml"
    config.chmod(0)
    try:
        (verdict,) = watcher.verify_anchors(workspace)
    finally:
        config.chmod(0o644)
    assert (verdict.verdict, verdict.reason) == (VERDICT_UNKNOWN, "unreadable")
    assert watcher.store.get_atom(atom.atom_id).status == "active"


def test_oversized_source_is_unknown_not_drift_and_is_never_parsed(
        watcher, workspace, monkeypatch):
    """Parsing costs CPU in the size of the source. Past the limit the file is
    reported instead of parsed, the memory keeps its status, and nothing new
    can be bound to it."""
    anchor = "src/payment.py::RefundService.process"
    atom = watcher.bind("proj", "refund_api", "v", turn_id=1,
                        anchor_path=anchor, workspace_root=workspace)
    source = workspace / "src" / "payment.py"
    good = source.read_text(encoding="utf-8")
    limit = len(good) + 10
    monkeypatch.setattr(anchor_watcher, "MAX_SOURCE_CHARS", limit)

    class NoParse:
        @staticmethod
        def parse(*_args, **_kwargs):
            raise AssertionError("an oversized source must not be parsed")

    real_ast = anchor_watcher.ast
    monkeypatch.setattr(anchor_watcher, "ast", NoParse)
    # valid Python, just past the limit
    source.write_text(good + "# " + "x" * limit + "\n", encoding="utf-8")

    (verdict,) = watcher.verify_anchors(workspace)
    assert (verdict.verdict, verdict.reason) == (VERDICT_UNKNOWN, "source_too_large")
    assert watcher.store.get_atom(atom.atom_id).status == "active"
    assert fingerprint_status(workspace, anchor) == (None, "source_too_large")
    with pytest.raises(AnchorError, match="source_too_large"):
        watcher.bind("proj", "other", "v", turn_id=2,
                     anchor_path=anchor, workspace_root=workspace)

    # exactly at the limit the source is read as before
    monkeypatch.setattr(anchor_watcher, "ast", real_ast)
    source.write_text(good + "#" * (limit - len(good)), encoding="utf-8")
    (verdict,) = watcher.verify_anchors(workspace)
    assert verdict.verdict == VERDICT_OK


def test_a_qualname_that_goes_past_a_leaf_node_is_missing(workspace):
    """``process`` is a function; it has no body of named definitions to
    look in, so nothing can be found below it."""
    qualname = "RefundService.process.inner"
    assert compute_symbol_fingerprint(workspace / "src" / "payment.py", qualname) is None
    assert fingerprint_status(workspace, f"src/payment.py::{qualname}") == (
        None, "symbol_missing")


def test_source_that_is_not_text_is_unknown_not_drift(watcher, workspace):
    atom = watcher.bind("proj", "refund_api", "v", turn_id=1,
                        anchor_path="src/payment.py::RefundService.process",
                        workspace_root=workspace)
    (workspace / "src" / "payment.py").write_bytes(b"\xff\xfe\x00\x9fbinary")
    (verdict,) = watcher.verify_anchors(workspace)
    assert (verdict.verdict, verdict.reason) == (VERDICT_UNKNOWN, "source_unparsable")
    assert watcher.store.get_atom(atom.atom_id).status == "active"
    assert fingerprint_status(workspace, "src/payment.py::RefundService.process") == (
        None, "source_unparsable")


def test_a_file_that_cannot_be_opened_is_unreadable(watcher, workspace, monkeypatch):
    """Whatever the operating system's reason, an error on the way to the
    bytes is ``unreadable`` for both kinds of anchor."""
    config = watcher.bind("proj", "config", "v", turn_id=1,
                          anchor_path="config.yaml", workspace_root=workspace)
    symbol = watcher.bind("proj", "hook", "v", turn_id=1,
                          anchor_path="src/payment.py::legacy_hook", workspace_root=workspace)
    def refuse(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "open", refuse)
    assert fingerprint_status(workspace, "config.yaml") == (None, "unreadable")
    assert fingerprint_status(workspace, "src/payment.py::legacy_hook") == (
        None, "unreadable")
    verdicts = {v.atom_id: (v.verdict, v.reason)
                for v in watcher.verify_anchors(workspace)}
    assert verdicts == {config.atom_id: (VERDICT_UNKNOWN, "unreadable"),
                        symbol.atom_id: (VERDICT_UNKNOWN, "unreadable")}
    assert watcher.store.get_atom(config.atom_id).status == "active"
    assert watcher.store.get_atom(symbol.atom_id).status == "active"


def test_drift_reasons_lists_what_drifted_and_nothing_else(watcher, workspace):
    config = watcher.bind("proj", "config", "timeout is 5", turn_id=1,
                          anchor_path="config.yaml", workspace_root=workspace)
    watcher.bind("proj", "hook", "still there", turn_id=1,
                 anchor_path="src/payment.py::legacy_hook", workspace_root=workspace)
    assert watcher.drift_reasons(workspace) == {}
    (workspace / "config.yaml").write_text("timeout: 30\n", encoding="utf-8")
    assert watcher.drift_reasons(workspace) == {config.atom_id: "content_changed"}
    # the drifted atom is no longer active, so a second scan has nothing to report
    assert watcher.drift_reasons(workspace) == {}


def test_file_hash_is_read_in_chunks(tmp_path, monkeypatch):
    """Memory use does not grow with the file: the hash is streamed, in chunks
    that need not line up with the end of the file."""
    payload = os.urandom(5 * 64 * 1024 + 7)
    big = tmp_path / "big.bin"
    big.write_bytes(payload)
    monkeypatch.setattr(anchor_watcher, "_HASH_CHUNK_BYTES", 64 * 1024)

    def no_whole_read(self):
        raise AssertionError("the file must not be read into memory at once")

    monkeypatch.setattr(Path, "read_bytes", no_whole_read)
    assert compute_file_sha256(big) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(OSError):
        compute_file_sha256(tmp_path / "missing.bin")


# --------------------------------------------------------------------- #
# re-validation: a drifted anchor that matches again starts a new version
# --------------------------------------------------------------------- #
def test_drifted_anchor_is_restored_as_a_new_version(watcher, workspace):
    config = workspace / "config.yaml"
    original = config.read_text(encoding="utf-8")
    atom = watcher.bind("proj", "config", "timeout is 5", turn_id=1,
                        anchor_path="config.yaml", workspace_root=workspace)
    config.write_text("timeout: 9\n", encoding="utf-8")
    (drifted,) = watcher.verify_anchors(workspace, turn_id=5)
    assert (drifted.verdict, drifted.reason) == (VERDICT_DRIFTED, "content_changed")

    config.write_text(original, encoding="utf-8")  # the edit was reverted
    verdicts = watcher.verify_anchors(workspace, turn_id=6)
    assert [(v.verdict, v.reason) for v in verdicts] == [(VERDICT_OK, "anchor_restored")]

    restored = watcher.store.get_active("proj", "config")
    assert restored.atom_id != atom.atom_id
    assert restored.value == atom.value
    assert restored.anchor_sha256 == atom.anchor_sha256
    assert (restored.valid_from_turn, restored.status) == (6, "active")
    # history is not rewritten: the drifted version keeps its window
    old = watcher.store.get_atom(atom.atom_id)
    assert (old.status, old.valid_from_turn, old.valid_to_turn) == (
        "anchor_drifted", 1, 5)
    assert watcher.store.verify_invariants() == []
    assert watcher.store.snapshot_as_of(5) == []  # the memory was out of use
    assert [a.value for a in watcher.store.snapshot_as_of(6)] == ["timeout is 5"]


def test_nothing_is_restored_while_the_anchor_still_differs(watcher, workspace):
    config = workspace / "config.yaml"
    watcher.bind("proj", "config", "v", turn_id=1, anchor_path="config.yaml",
                 workspace_root=workspace)
    config.write_text("timeout: 9\n", encoding="utf-8")
    watcher.verify_anchors(workspace, turn_id=5)
    assert watcher.verify_anchors(workspace, turn_id=6) == []
    assert watcher.store.get_active("proj", "config") is None
    assert watcher.store.count() == 1


def test_restore_does_not_override_a_newer_version(watcher, workspace):
    (workspace / "notes.md").write_text("notes v1\n", encoding="utf-8")
    config = workspace / "config.yaml"
    original = config.read_text(encoding="utf-8")
    atom = watcher.bind("proj", "cfg", "v1", turn_id=1, anchor_path="config.yaml",
                        workspace_root=workspace)
    config.write_text("timeout: 9\n", encoding="utf-8")
    watcher.verify_anchors(workspace, turn_id=3)
    newer = watcher.bind("proj", "cfg", "v2", turn_id=4, anchor_path="notes.md",
                         workspace_root=workspace)

    config.write_text(original, encoding="utf-8")
    assert watcher.verify_anchors(workspace, turn_id=7) == [
        AnchorVerdict(newer.atom_id, "notes.md", VERDICT_OK, None, newer.anchor_sha256)]
    assert watcher.store.get_active("proj", "cfg").atom_id == newer.atom_id
    assert watcher.store.get_atom(atom.atom_id).status == "anchor_drifted"
    assert watcher.store.count() == 2
