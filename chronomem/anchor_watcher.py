"""Code and file fingerprint anchor drift detector (PRD v2.0, FR-A01 and FR-A02).

Memory atoms written for engineering contexts may bind an ``anchor_path``
pointing at a workspace file, optionally at a specific Python AST symbol
(``src/payment.py::RefundService.process``). At write time the SHA256
fingerprint of the file content (or of the symbol's source segment) is
persisted in ``anchor_sha256``.

:class:`AnchorWatcher.verify_anchors` re-scans the bound workspace files and
transitions atoms whose anchor has drifted to ``status='anchor_drifted'``:

* bound file deleted            -> ``file_deleted``
* bound AST symbol disappeared  -> ``symbol_missing``
* file/symbol content changed   -> ``content_changed``

A read error is not drift. An anchor whose file cannot be read, whose source
does not parse or is too large to parse, or whose path falls outside the
workspace gets the verdict ``unknown`` and the atom keeps its status. When a
drifted anchor matches its stored fingerprint again and nothing newer exists
for its key, a later scan starts a new active version; the drifted version
keeps its window, so history is not rewritten.

Anchors are workspace-relative. Absolute paths and paths that resolve outside
the workspace root (``..`` segments, symlinks pointing elsewhere) are rejected
before any file is read.
"""

from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from chronomem.store import Atom, MemoryStore

__all__ = [
    "MAX_SOURCE_CHARS",
    "VERDICT_DRIFTED",
    "VERDICT_OK",
    "VERDICT_UNKNOWN",
    "AnchorError",
    "AnchorVerdict",
    "AnchorWatcher",
    "compute_anchor_fingerprint",
    "compute_file_sha256",
    "compute_symbol_fingerprint",
    "fingerprint_status",
    "parse_anchor",
    "resolve_anchor",
]

# a workspace root: a path string or any path-like object
Workspace = Union[str, "os.PathLike[str]"]

VERDICT_OK = "ok"
VERDICT_DRIFTED = "drifted"
VERDICT_UNKNOWN = "unknown"

# verdicts of _symbol_fingerprint -> the drift reason reported for them
_SYMBOL_REASONS = {"missing": "symbol_missing", "unparsable": "source_unparsable",
                   "unreadable": "unreadable", "too_large": "source_too_large"}

# Parsing is CPU-bound in the size of the source, and a Python file this large
# is not something a memory should point into. Counted in characters; a UTF-8
# source never has more than four times as many bytes.
MAX_SOURCE_CHARS = 8 << 20
_HASH_CHUNK_BYTES = 1 << 20


class AnchorError(ValueError):
    """An anchor path cannot be resolved inside its workspace."""

    def __init__(self, anchor_path: str, reason: str) -> None:
        super().__init__(f"anchor {anchor_path!r} cannot be used: {reason}")
        self.anchor_path = anchor_path
        self.reason = reason


def parse_anchor(anchor_path: str) -> tuple[str, str | None]:
    """Split ``file.py::Class.method`` into ``(file, qualname_or_None)``."""
    if "::" in anchor_path:
        path, qualname = anchor_path.split("::", 1)
        return path, qualname or None
    return anchor_path, None


def resolve_anchor(workspace_root: Workspace, anchor_path: str) -> tuple[Path, str | None]:
    """Resolve an anchor to ``(path, qualname)`` inside the workspace.

    Raises :class:`AnchorError` for absolute paths and for paths that escape
    the workspace once symlinks are resolved.
    """
    rel, qualname = parse_anchor(anchor_path)
    if (not rel or rel.startswith(("/", "\\"))
            or Path(rel).is_absolute() or Path(rel).drive):
        raise AnchorError(anchor_path, "the path must be relative to the workspace")
    root = Path(workspace_root).resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise AnchorError(anchor_path, "the path resolves outside the workspace")
    return path, qualname


def compute_file_sha256(path: Path) -> str:
    """SHA256 of a file's bytes, read in chunks: memory use does not grow with
    the file. Raises ``OSError`` when the file cannot be read."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_ast_node(tree: ast.AST, qualname: str) -> ast.AST | None:
    """Locate a class or function by dotted qualname."""
    node: ast.AST = tree
    for part in qualname.split("."):
        child = next(
            (stmt for stmt in getattr(node, "body", ())
             if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
             and stmt.name == part),
            None)
        if child is None:
            return None
        node = child
    return node


def _symbol_fingerprint(path: Path, qualname: str) -> tuple[str, str | None]:
    """``('ok', digest)``, or a status without fingerprint: ``unreadable``,
    ``unparsable``, ``too_large`` or ``missing``."""
    try:
        with path.open(encoding="utf-8") as handle:
            # one more than the limit is enough to tell; the rest is not read
            source = handle.read(MAX_SOURCE_CHARS + 1)
    except OSError:
        return "unreadable", None
    except UnicodeDecodeError:
        return "unparsable", None
    if len(source) > MAX_SOURCE_CHARS:
        return "too_large", None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # ValueError covers inputs ast cannot accept (e.g. null bytes)
        return "unparsable", None
    node = _find_ast_node(tree, qualname)
    if node is None:
        return "missing", None
    segment = ast.get_source_segment(source, node)
    payload = segment if segment is not None else ast.dump(node)
    return "ok", hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_symbol_fingerprint(path: Path, qualname: str) -> str | None:
    """SHA256 over the source segment of the AST node named ``qualname``.

    Returns ``None`` when the file cannot be read or parsed, or the symbol is
    absent. Formatting-sensitive by design: any edit inside the symbol changes
    the fingerprint, which is exactly the drift signal ChronoMem needs.
    """
    status, digest = _symbol_fingerprint(path, qualname)
    return digest if status == "ok" else None


def fingerprint_status(
    workspace_root: Workspace, anchor_path: str
) -> tuple[str | None, str | None]:
    """``(fingerprint, reason)`` for an anchor spec.

    ``reason`` is ``None`` when a fingerprint was computed, otherwise one of
    ``file_missing``, ``symbol_missing``, ``source_unparsable``,
    ``source_too_large``, ``unreadable``.
    Raises :class:`AnchorError` for paths outside the workspace.
    """
    path, qualname = resolve_anchor(workspace_root, anchor_path)
    try:
        if not path.is_file():
            return None, "file_missing"
        if qualname is None:
            return compute_file_sha256(path), None
        status, digest = _symbol_fingerprint(path, qualname)
    except OSError:
        return None, "unreadable"
    if status == "ok":
        return digest, None
    return None, _SYMBOL_REASONS[status]


def compute_anchor_fingerprint(workspace_root: Workspace, anchor_path: str) -> str | None:
    """Fingerprint for an anchor spec: file hash, or AST symbol segment hash.

    Returns ``None`` when no fingerprint can be computed (file missing, symbol
    absent, source unreadable). Raises :class:`AnchorError` when the anchor is
    absolute or resolves outside the workspace.
    """
    return fingerprint_status(workspace_root, anchor_path)[0]


@dataclass(frozen=True)
class AnchorVerdict:
    atom_id: int
    anchor_path: str
    verdict: str  # "ok" | "drifted" | "unknown"
    reason: str | None = None  # file_deleted | symbol_missing | content_changed | ...
    current_sha256: str | None = None


class AnchorWatcher:
    """Detects external code drift for anchor-bound memory atoms."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ #
    def bind(
        self,
        entity: str,
        slot: str,
        value: Any,
        turn_id: int,
        anchor_path: str,
        workspace_root: Workspace,
        *,
        namespace: str = "default",
        summary_text: str = "",
        source_turn_id: str | None = None,
    ) -> Atom:
        """Write an anchor-bound memory atom, persisting the fingerprint.

        Raises :class:`AnchorError` when no fingerprint can be taken: the
        anchor escapes the workspace, or its file or symbol does not exist.
        Binding to something that is already gone would store an empty
        fingerprint and make the very first scan report drift.
        """
        fingerprint, reason = fingerprint_status(Path(workspace_root), anchor_path)
        if fingerprint is None:
            raise AnchorError(anchor_path, f"no fingerprint can be taken ({reason})")
        return self.store.insert_atom(
            entity, slot, value, turn_id,
            namespace=namespace,
            summary_text=summary_text,
            source_turn_id=source_turn_id,
            anchor_path=anchor_path,
            anchor_sha256=fingerprint,
        )

    # ------------------------------------------------------------------ #
    def verify_anchors(
        self,
        workspace_root: Workspace,
        *,
        namespace: str | None = None,
        turn_id: int | None = None,
    ) -> list[AnchorVerdict]:
        """Scan anchored atoms against the workspace and apply what changed.

        Returns one :class:`AnchorVerdict` per active anchored atom, plus one
        with reason ``anchor_restored`` for each re-validated atom. Active
        atoms whose anchor drifted are transitioned to ``status='anchor_drifted'``
        (single-active invariant preserved; ``valid_to_turn`` closed at
        ``turn_id`` or the store's max turn).

        A drifted atom is looked at again only when it is still the latest
        version of its key. If its anchor matches the stored fingerprint once
        more, a new active version is started at ``turn_id``.
        """
        root = Path(workspace_root)
        if turn_id is None:
            turn_id = self.store.max_turn()

        verdicts: list[AnchorVerdict] = []
        for atom in self.store.all_atoms(namespace=namespace):
            anchor_path = atom.anchor_path
            if anchor_path is None:
                continue
            if atom.status == "active":
                verdict = self._check_atom(root, atom)
                verdicts.append(verdict)
                if verdict.verdict == VERDICT_DRIFTED:
                    self.store.deactivate(
                        atom.atom_id,
                        new_status="anchor_drifted",
                        valid_to_turn=turn_id,
                    )
            elif atom.status == "anchor_drifted" and self._is_latest_version(atom):
                verdict = self._check_atom(root, atom)
                if verdict.verdict == VERDICT_OK:
                    restored = self.store.insert_atom(
                        atom.entity, atom.slot, atom.value, turn_id,
                        namespace=atom.namespace,
                        summary_text=atom.summary_text,
                        source_turn_id=atom.source_turn_id,
                        anchor_path=anchor_path,
                        anchor_sha256=verdict.current_sha256,
                    )
                    verdicts.append(AnchorVerdict(
                        restored.atom_id, anchor_path, VERDICT_OK,
                        "anchor_restored", verdict.current_sha256,
                    ))
        return verdicts

    # ------------------------------------------------------------------ #
    def _is_latest_version(self, atom: Atom) -> bool:
        versions = self.store.versions(atom.entity, atom.slot, namespace=atom.namespace)
        return bool(versions) and versions[-1].atom_id == atom.atom_id

    def _check_atom(self, root: Path, atom: Atom) -> AnchorVerdict:
        anchor_path = atom.anchor_path or ""
        try:
            path, qualname = resolve_anchor(root, anchor_path)
        except AnchorError as exc:
            return AnchorVerdict(atom.atom_id, anchor_path, VERDICT_UNKNOWN, exc.reason, None)

        current: str | None
        try:
            if not path.is_file():
                return AnchorVerdict(atom.atom_id, anchor_path,
                                     VERDICT_DRIFTED, "file_deleted", None)
            if qualname is None:
                current = compute_file_sha256(path)
            else:
                status, current = _symbol_fingerprint(path, qualname)
                if status != "ok":
                    verdict = VERDICT_DRIFTED if status == "missing" else VERDICT_UNKNOWN
                    return AnchorVerdict(atom.atom_id, anchor_path, verdict,
                                         _SYMBOL_REASONS[status], None)
        except OSError:
            return AnchorVerdict(atom.atom_id, anchor_path,
                                 VERDICT_UNKNOWN, "unreadable", None)

        if current == atom.anchor_sha256:
            return AnchorVerdict(atom.atom_id, anchor_path, VERDICT_OK, None, current)
        return AnchorVerdict(atom.atom_id, anchor_path,
                             VERDICT_DRIFTED, "content_changed", current)

    # ------------------------------------------------------------------ #
    def drift_reasons(self, workspace_root: Workspace, *,
                      namespace: str | None = None) -> dict[int, str]:
        """Convenience map ``atom_id -> drift reason`` for drifted atoms."""
        return {
            v.atom_id: v.reason
            for v in self.verify_anchors(workspace_root, namespace=namespace)
            if v.verdict == VERDICT_DRIFTED and v.reason is not None
        }
