"""MVCC atomic state storage engine for ChronoMem (PRD v2.0, FR-W01 and FR-W02).

Implements the multi-version ``memory_atoms`` table on SQLite with:

* full lifecycle fields (``status`` / ``valid_from_turn`` / ``valid_to_turn``)
* bidirectional version chain (``supersedes`` / ``superseded_by``)
* provenance and code-anchor fields (``source_turn_id`` / ``anchor_path`` /
  ``anchor_sha256``)
* a full-text index (``memory_fts``) kept in sync by triggers; it covers
  every version, including expired, retracted and drifted ones, because time
  travel and abstention notices have to recall those versions
* single-machine multi-process safety (write-ahead logging, busy timeout,
  retry on write conflicts)

Core database invariant (PRD v2.0, FR-W02): for any ``(namespace, entity, slot)``
there is **at most one** record with ``status == 'active'`` at any time.
The invariant is enforced physically by a partial unique index so that even
raw SQL writes cannot violate it.

Two temporal rules are enforced on the write path:

* a new version may not start before any existing version of the same key
  has ended (:class:`TimeOrderError`);
* visibility windows of one key never overlap (checked by
  :meth:`MemoryStore.verify_invariants`).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from chronomem.tokenizer import make_summary_text

__all__ = [
    "FTS_INDEX_VERSION",
    "STATUSES",
    "Atom",
    "MemoryStore",
    "TimeOrderError",
]

STATUSES = ("active", "stale", "retracted", "anchor_drifted")

# Bump when the layout of the full-text index changes. Opening a store whose
# recorded version differs rebuilds the index once, before the sync triggers
# exist (databases written by v0.1 kept the retrieval text only in the index).
FTS_INDEX_VERSION = 1
_FTS_INDEX_VERSION_KEY = "fts_index_version"

_DEFAULT_DB = "chronomem.db"
_BUSY_TIMEOUT_MS = 10_000
_TXN_ATTEMPTS = 6
_TXN_BACKOFF_S = 0.02

_TABLES = """
-- Engine-owned key/value metadata (index version now, schema version later).
CREATE TABLE IF NOT EXISTS meta (
    key             TEXT    PRIMARY KEY,
    value           TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_atoms (
    atom_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace       TEXT    NOT NULL DEFAULT 'default',
    entity          TEXT    NOT NULL,
    slot            TEXT    NOT NULL,
    value_json      TEXT    NOT NULL,
    summary_text    TEXT    NOT NULL DEFAULT '',
    status          TEXT    NOT NULL
                    CHECK (status IN ('active', 'stale', 'retracted', 'anchor_drifted')),
    valid_from_turn INTEGER NOT NULL,
    valid_to_turn   INTEGER,
    superseded_by   INTEGER REFERENCES memory_atoms(atom_id),
    supersedes      INTEGER REFERENCES memory_atoms(atom_id),
    source_turn_id  TEXT,
    anchor_path     TEXT,
    anchor_sha256   TEXT,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_atoms_key
    ON memory_atoms (namespace, entity, slot);
CREATE INDEX IF NOT EXISTS idx_atoms_status
    ON memory_atoms (status);
CREATE INDEX IF NOT EXISTS idx_atoms_supersedes
    ON memory_atoms (supersedes);

-- FR-W02 (PRD v2.0), enforced by the database itself:
-- at most ONE 'active' record per (namespace, entity, slot) at any time.
CREATE UNIQUE INDEX IF NOT EXISTS uq_one_active_per_key
    ON memory_atoms (namespace, entity, slot) WHERE status = 'active';

-- Full-text index over the retrieval text of every version. It is an
-- external-content table: the text lives in memory_atoms.summary_text and
-- only the inverted index is stored here.
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    summary_text,
    content='memory_atoms',
    content_rowid='atom_id',
    tokenize='unicode61'
);
"""

# Keep memory_fts in sync with memory_atoms.summary_text. The 'delete' command
# must be given the text that was indexed before the change; for triggers that
# is exactly old.summary_text. A plain INSERT OR REPLACE would leave the old
# terms behind.
_TRIGGERS = """
CREATE TRIGGER IF NOT EXISTS memory_atoms_fts_ai AFTER INSERT ON memory_atoms BEGIN
    INSERT INTO memory_fts(rowid, summary_text) VALUES (new.atom_id, new.summary_text);
END;
CREATE TRIGGER IF NOT EXISTS memory_atoms_fts_ad AFTER DELETE ON memory_atoms BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, summary_text)
    VALUES ('delete', old.atom_id, old.summary_text);
END;
CREATE TRIGGER IF NOT EXISTS memory_atoms_fts_au AFTER UPDATE OF summary_text ON memory_atoms BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, summary_text)
    VALUES ('delete', old.atom_id, old.summary_text);
    INSERT INTO memory_fts(rowid, summary_text) VALUES (new.atom_id, new.summary_text);
END;
"""
_TRIGGER_NAMES = ("memory_atoms_fts_ai", "memory_atoms_fts_ad", "memory_atoms_fts_au")


class TimeOrderError(ValueError):
    """A version would start (or end) before an existing version of the same key."""


@dataclass(frozen=True)
class Atom:
    """One immutable version of a memory atom."""

    atom_id: int
    namespace: str
    entity: str
    slot: str
    value_json: str
    summary_text: str
    status: str
    valid_from_turn: int
    valid_to_turn: int | None
    superseded_by: int | None
    supersedes: int | None
    source_turn_id: str | None = None
    anchor_path: str | None = None
    anchor_sha256: str | None = None
    created_at: str | None = None

    @property
    def value(self) -> Any:
        """Parsed ``value_json`` (dict / list / scalar)."""
        return json.loads(self.value_json)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.namespace, self.entity, self.slot)

    @property
    def is_live_at(self) -> bool:
        """Whether this atom is currently the live (active) version."""
        return self.status == "active"

    def valid_at_turn(self, turn_id: int) -> bool:
        """MVCC visibility rule: ``valid_from <= t AND (valid_to IS NULL OR valid_to > t)``."""
        if turn_id < self.valid_from_turn:
            return False
        return self.valid_to_turn is None or self.valid_to_turn > turn_id

    def as_dict(self) -> dict[str, Any]:
        return {
            "atom_id": self.atom_id,
            "namespace": self.namespace,
            "entity": self.entity,
            "slot": self.slot,
            "value_json": self.value_json,
            "summary_text": self.summary_text,
            "status": self.status,
            "valid_from_turn": self.valid_from_turn,
            "valid_to_turn": self.valid_to_turn,
            "superseded_by": self.superseded_by,
            "supersedes": self.supersedes,
            "source_turn_id": self.source_turn_id,
            "anchor_path": self.anchor_path,
            "anchor_sha256": self.anchor_sha256,
            "created_at": self.created_at,
        }


class MemoryStore:
    """Thread-safe MVCC memory-atom store backed by a single SQLite file.

    Several processes may open the same file (each MCP client starts its own
    process). Writes are serialized by SQLite's write lock; a busy timeout and
    a bounded retry keep concurrent writers from failing with ``database is
    locked`` under normal load.
    """

    def __init__(self, db_path: str = _DEFAULT_DB) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path, check_same_thread=False, timeout=_BUSY_TIMEOUT_MS / 1000
        )
        try:
            self._open()
        except BaseException:
            self._conn.close()  # never leave a half-initialised connection behind
            raise

    def _open(self) -> None:
        """Apply pragmas, create the schema, upgrade the index, install triggers."""
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        # WAL lets readers proceed while another process is writing. Filesystems
        # that do not support it keep the default rollback journal.
        with contextlib.suppress(sqlite3.OperationalError):
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        try:
            self._conn.executescript(_TABLES)
        except sqlite3.OperationalError as exc:
            if "fts5" in str(exc).lower() or "no such module" in str(exc).lower():
                raise RuntimeError(
                    "ChronoMem needs SQLite with the FTS5 extension; this Python's "
                    f"SQLite build does not have it ({exc})"
                ) from exc
            raise
        if self._meta_get(_FTS_INDEX_VERSION_KEY) != str(FTS_INDEX_VERSION):
            self._upgrade_fts_index()
        self._conn.executescript(_TRIGGERS)

    # ------------------------------------------------------------------ #
    # low-level helpers
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Close the connection, checkpointing the write-ahead log first.

        After the last connection closes, the database is a single
        self-contained file again (the WAL sidecar files are removed).
        """
        with self._lock:
            try:
                mode = self._conn.execute("PRAGMA journal_mode").fetchone()[0]
                if str(mode).lower() == "wal":
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass  # best effort: other connections may still hold the log
            self._conn.close()

    def _meta_get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Explicit transaction: all-or-nothing multi-statement transitions.

        ``BEGIN IMMEDIATE`` takes the write lock up front, so a conflicting
        writer in another process is detected here rather than at commit. On a
        lock conflict the attempt is retried with a short backoff.
        """
        for attempt in range(_TXN_ATTEMPTS):
            with self._lock:
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc) and "busy" not in str(exc):
                        raise
                else:
                    try:
                        yield self._conn
                    except BaseException:
                        self._conn.rollback()
                        raise
                    else:
                        self._conn.commit()
                    return
            time.sleep(_TXN_BACKOFF_S * (attempt + 1))
        raise sqlite3.OperationalError(
            "database is locked: another process held the write lock for too long"
        )

    def rebuild_fts_index(self) -> int:
        """Rebuild the full-text index from ``memory_atoms``; returns the rows indexed.

        The index is cleared with FTS5's ``'delete-all'`` command rather than
        ``DELETE FROM memory_fts``: the plain delete reads each row's old text
        from the content table, so it leaves index entries behind when the
        content row is already gone.
        """
        with self._transaction() as conn:
            conn.execute("INSERT INTO memory_fts(memory_fts) VALUES ('delete-all')")
            conn.execute(
                "INSERT INTO memory_fts(rowid, summary_text) "
                "SELECT atom_id, summary_text FROM memory_atoms"
            )
        return self.count()

    def _upgrade_fts_index(self) -> None:
        """One-time upgrade: fill in retrieval text, rebuild the index, record the version.

        Databases written by v0.1 kept the retrieval text only in the index
        and had no sync triggers. The sync triggers are dropped for the
        duration so that filling in ``summary_text`` cannot leave stale terms
        behind; the index is rebuilt from scratch anyway.
        """
        with self._transaction() as conn:
            for name in _TRIGGER_NAMES:
                conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            rows = conn.execute(
                "SELECT atom_id, entity, slot, value_json, summary_text FROM memory_atoms"
                " WHERE summary_text = ''"
            ).fetchall()
            for row in rows:
                text = make_summary_text(
                    row["entity"], row["slot"], json.loads(row["value_json"])
                )
                conn.execute(
                    "UPDATE memory_atoms SET summary_text = ? WHERE atom_id = ?",
                    (text, row["atom_id"]),
                )
            conn.execute("INSERT INTO memory_fts(memory_fts) VALUES ('delete-all')")
            conn.execute(
                "INSERT INTO memory_fts(rowid, summary_text) "
                "SELECT atom_id, summary_text FROM memory_atoms"
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                (_FTS_INDEX_VERSION_KEY, str(FTS_INDEX_VERSION)),
            )

    def _inserted(self, cur: sqlite3.Cursor) -> Atom:
        """The atom a statement in the current transaction has just inserted."""
        row_id = cur.lastrowid
        atom = None if row_id is None else self.get_atom(row_id)
        if atom is None:  # pragma: no cover — the row is visible to this transaction
            raise RuntimeError("the inserted atom could not be read back")
        return atom

    @staticmethod
    def _row_to_atom(row: sqlite3.Row) -> Atom:
        return Atom(
            atom_id=row["atom_id"],
            namespace=row["namespace"],
            entity=row["entity"],
            slot=row["slot"],
            value_json=row["value_json"],
            summary_text=row["summary_text"],
            status=row["status"],
            valid_from_turn=row["valid_from_turn"],
            valid_to_turn=row["valid_to_turn"],
            superseded_by=row["superseded_by"],
            supersedes=row["supersedes"],
            source_turn_id=row["source_turn_id"],
            anchor_path=row["anchor_path"],
            anchor_sha256=row["anchor_sha256"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _assert_time_order(conn: sqlite3.Connection, namespace: str, entity: str,
                           slot: str, turn_id: int) -> None:
        """A new version may not start before any version of its key has ended."""
        rows = conn.execute(
            """
            SELECT valid_from_turn, valid_to_turn FROM memory_atoms
             WHERE namespace = ? AND entity = ? AND slot = ?
            """,
            (namespace, entity, slot),
        ).fetchall()
        high_water = max(
            (
                int(r["valid_from_turn"])
                if r["valid_to_turn"] is None
                else max(int(r["valid_from_turn"]), int(r["valid_to_turn"]))
                for r in rows
            ),
            default=None,
        )
        if high_water is not None and turn_id < high_water:
            raise TimeOrderError(
                f"turn {turn_id} is earlier than turn {high_water}, up to which "
                f"'{namespace}/{entity}/{slot}' has already been written"
            )

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
    def insert_atom(
        self,
        entity: str,
        slot: str,
        value: Any,
        turn_id: int,
        *,
        namespace: str = "default",
        summary_text: str = "",
        status: str = "active",
        supersedes: int | None = None,
        source_turn_id: str | None = None,
        anchor_path: str | None = None,
        anchor_sha256: str | None = None,
    ) -> Atom:
        """Insert a new atom version.

        ``summary_text`` defaults to the normalized retrieval text derived
        from ``entity``, ``slot`` and ``value``.

        Raises ``sqlite3.IntegrityError`` if inserting a second ``active``
        version for the same key (invariant enforced by partial unique index)
        and :class:`TimeOrderError` if ``turn_id`` precedes the end of an
        existing version of the same key.
        """
        if status not in STATUSES:
            raise ValueError(f"invalid status: {status!r}")
        value_json = json.dumps(value, ensure_ascii=False)
        summary_text = summary_text or make_summary_text(entity, slot, value)
        with self._transaction() as conn:
            self._assert_time_order(conn, namespace, entity, slot, int(turn_id))
            cur = conn.execute(
                """
                INSERT INTO memory_atoms
                    (namespace, entity, slot, value_json, summary_text, status,
                     valid_from_turn, valid_to_turn, superseded_by, supersedes,
                     source_turn_id, anchor_path, anchor_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    namespace,
                    entity,
                    slot,
                    value_json,
                    summary_text,
                    status,
                    int(turn_id),
                    supersedes,
                    source_turn_id,
                    anchor_path,
                    anchor_sha256,
                ),
            )
            return self._inserted(cur)

    def deactivate(
        self,
        atom_id: int,
        *,
        new_status: str,
        valid_to_turn: int,
        superseded_by: int | None = None,
    ) -> Atom | None:
        """End the validity window of the *currently active* atom.

        Only an ``active`` atom may be transitioned; returns the updated atom
        or ``None`` when ``atom_id`` does not exist / is not active.
        """
        if new_status not in STATUSES or new_status == "active":
            raise ValueError(f"deactivate target status must not be 'active': {new_status!r}")
        with self._transaction() as conn:
            cur = conn.execute(
                "SELECT * FROM memory_atoms WHERE atom_id = ? AND status = 'active'",
                (atom_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            if int(valid_to_turn) < int(row["valid_from_turn"]):
                raise TimeOrderError(
                    f"turn {valid_to_turn} is earlier than turn {row['valid_from_turn']}, "
                    f"at which atom {atom_id} became valid"
                )
            conn.execute(
                """
                UPDATE memory_atoms
                   SET status = ?, valid_to_turn = ?, superseded_by = ?
                 WHERE atom_id = ?
                """,
                (new_status, int(valid_to_turn), superseded_by, atom_id),
            )
            return self.get_atom(atom_id)

    def supersede(
        self,
        entity: str,
        slot: str,
        value: Any,
        turn_id: int,
        *,
        namespace: str = "default",
        summary_text: str = "",
        source_turn_id: str | None = None,
        anchor_path: str | None = None,
        anchor_sha256: str | None = None,
    ) -> tuple[Atom | None, Atom]:
        """Atomic MVCC SUPERSEDE transition (PRD v2.0, FR-W01).

        Inside a **single transaction**:

        1. the current ``active`` record (if any) is closed:
           ``status='stale'``, ``valid_to_turn=turn_id``;
        2. a new ``active`` record is inserted with ``supersedes=old_id``;
        3. the old record's ``superseded_by`` is back-filled with ``new_id``.

        If no active record exists this degenerates to ADD. Returns
        ``(old_atom_or_None, new_atom)``. Raises :class:`TimeOrderError`
        when ``turn_id`` precedes the start of the current active version.
        """
        value_json = json.dumps(value, ensure_ascii=False)
        summary_text = summary_text or make_summary_text(entity, slot, value)
        with self._transaction() as conn:
            old_row = conn.execute(
                """
                SELECT * FROM memory_atoms
                 WHERE namespace = ? AND entity = ? AND slot = ? AND status = 'active'
                """,
                (namespace, entity, slot),
            ).fetchone()
            old_id: int | None = old_row["atom_id"] if old_row is not None else None

            if old_id is not None and int(turn_id) < int(old_row["valid_from_turn"]):
                raise TimeOrderError(
                    f"turn {turn_id} is earlier than turn {old_row['valid_from_turn']}, "
                    f"at which the active version of '{namespace}/{entity}/{slot}' became valid"
                )
            self._assert_time_order(conn, namespace, entity, slot, int(turn_id))

            if old_id is not None:
                conn.execute(
                    """
                    UPDATE memory_atoms
                       SET status = 'stale', valid_to_turn = ?
                     WHERE atom_id = ?
                    """,
                    (int(turn_id), old_id),
                )

            cur = conn.execute(
                """
                INSERT INTO memory_atoms
                    (namespace, entity, slot, value_json, summary_text, status,
                     valid_from_turn, valid_to_turn, superseded_by, supersedes,
                     source_turn_id, anchor_path, anchor_sha256)
                VALUES (?, ?, ?, ?, ?, 'active', ?, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    namespace,
                    entity,
                    slot,
                    value_json,
                    summary_text,
                    int(turn_id),
                    old_id,
                    source_turn_id,
                    anchor_path,
                    anchor_sha256,
                ),
            )
            new_atom = self._inserted(cur)
            new_id = new_atom.atom_id

            if old_id is not None:
                conn.execute(
                    "UPDATE memory_atoms SET superseded_by = ? WHERE atom_id = ?",
                    (new_id, old_id),
                )

            old_atom = self.get_atom(old_id) if old_id is not None else None
            return old_atom, new_atom

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #
    def get_atom(self, atom_id: int) -> Atom | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_atoms WHERE atom_id = ?", (atom_id,)
            ).fetchone()
        return self._row_to_atom(row) if row is not None else None

    def get_active(
        self, entity: str, slot: str, *, namespace: str = "default"
    ) -> Atom | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM memory_atoms
                 WHERE namespace = ? AND entity = ? AND slot = ? AND status = 'active'
                """,
                (namespace, entity, slot),
            ).fetchone()
        return self._row_to_atom(row) if row is not None else None

    def versions(
        self, entity: str, slot: str, *, namespace: str = "default"
    ) -> list[Atom]:
        """All versions of a key ordered along the version chain."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_atoms
                 WHERE namespace = ? AND entity = ? AND slot = ?
                 ORDER BY valid_from_turn ASC, atom_id ASC
                """,
                (namespace, entity, slot),
            ).fetchall()
        return [self._row_to_atom(r) for r in rows]

    def snapshot_as_of(
        self,
        turn_id: int,
        *,
        namespace: str | None = None,
        entity: str | None = None,
    ) -> list[Atom]:
        """World state at historical ``turn_id`` (MVCC visibility windows)."""
        sql = """
              SELECT * FROM memory_atoms
               WHERE valid_from_turn <= :t
                 AND (valid_to_turn IS NULL OR valid_to_turn > :t)
            """
        params: dict[str, Any] = {"t": int(turn_id)}
        if namespace is not None:
            sql += " AND namespace = :ns"
            params["ns"] = namespace
        if entity is not None:
            sql += " AND entity = :ent"
            params["ent"] = entity
        sql += " ORDER BY entity, slot, valid_from_turn"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_atom(r) for r in rows]

    def all_atoms(self, *, namespace: str | None = None) -> list[Atom]:
        if namespace is None:
            sql = "SELECT * FROM memory_atoms ORDER BY atom_id"
            params: tuple[Any, ...] = ()
        else:
            sql = "SELECT * FROM memory_atoms WHERE namespace = ? ORDER BY atom_id"
            params = (namespace,)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_atom(r) for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM memory_atoms").fetchone()[0])

    def max_turn(self) -> int:
        """Highest turn id ever written (0 for an empty store)."""
        with self._lock:
            val = self._conn.execute(
                "SELECT MAX(valid_from_turn) FROM memory_atoms"
            ).fetchone()[0]
        return int(val) if val is not None else 0

    # ------------------------------------------------------------------ #
    # invariant & chain verification
    # ------------------------------------------------------------------ #
    def verify_invariants(self) -> list[str]:
        """Return a list of human-readable invariant violations (empty == OK).

        Checks:
        1. at most one ``active`` record per ``(namespace, entity, slot)``;
        2. ``active`` records have an open validity window (``valid_to_turn IS NULL``);
        3. non-active records have a closed validity window;
        4. ``supersedes``/``superseded_by`` are mutually consistent;
        5. stale versions form one contiguous chain per key
           (successor begins exactly where predecessor ends);
        6. a closed window does not end before it starts;
        7. visibility windows of one key do not overlap.
        """
        problems: list[str] = []
        atoms = self.all_atoms()
        by_key: dict[tuple[str, str, str], list[Atom]] = {}
        for a in atoms:
            by_key.setdefault(a.key, []).append(a)
            # rule 2/3: window closure matches status
            if a.status == "active" and a.valid_to_turn is not None:
                problems.append(
                    f"atom {a.atom_id}: active but valid_to_turn={a.valid_to_turn}"
                )
            if a.status != "active" and a.valid_to_turn is None:
                problems.append(f"atom {a.atom_id}: {a.status} but valid_to_turn is NULL")
            # rule 6: no inverted windows
            if a.valid_to_turn is not None and a.valid_to_turn < a.valid_from_turn:
                problems.append(
                    f"atom {a.atom_id}: window is inverted "
                    f"(valid_from_turn={a.valid_from_turn}, valid_to_turn={a.valid_to_turn})"
                )

        for key, group in by_key.items():
            actives = [a for a in group if a.status == "active"]
            if len(actives) > 1:
                problems.append(
                    f"key {key}: {len(actives)} active atoms "
                    f"{[a.atom_id for a in actives]}"
                )
            by_id = {a.atom_id: a for a in group}
            for a in group:
                # rule 4: bidirectional chain consistency
                if a.supersedes is not None:
                    prev = by_id.get(a.supersedes)
                    if prev is None:
                        problems.append(
                            f"atom {a.atom_id}: supersedes missing atom {a.supersedes}"
                        )
                    elif prev.superseded_by != a.atom_id:
                        problems.append(
                            f"atom {a.atom_id}: supersedes {prev.atom_id} but "
                            f"{prev.atom_id}.superseded_by={prev.superseded_by}"
                        )
                    elif prev.status != "stale":
                        problems.append(
                            f"atom {a.atom_id}: supersedes {prev.atom_id} whose "
                            f"status is {prev.status} (expected stale)"
                        )
                    elif prev.valid_to_turn != a.valid_from_turn:
                        problems.append(
                            f"atom {a.atom_id}: valid_from_turn={a.valid_from_turn} "
                            f"but predecessor {prev.atom_id} closed at "
                            f"valid_to_turn={prev.valid_to_turn}"
                        )
                if a.superseded_by is not None:
                    nxt = by_id.get(a.superseded_by)
                    if nxt is None:
                        problems.append(
                            f"atom {a.atom_id}: superseded_by missing atom "
                            f"{a.superseded_by}"
                        )
                    elif nxt.supersedes != a.atom_id:
                        problems.append(
                            f"atom {a.atom_id}: superseded_by {nxt.atom_id} but "
                            f"{nxt.atom_id}.supersedes={nxt.supersedes}"
                        )
                # rule 4b: only stale atoms may be superseded
                if a.status != "stale" and a.superseded_by is not None:
                    problems.append(
                        f"atom {a.atom_id}: status={a.status} must not have "
                        f"superseded_by set"
                    )

            # rule 7: along the key's timeline, a version may only start once every
            # earlier version is no longer visible. Compare with the window that
            # reaches furthest, not with the previous version: a long window can
            # hide behind a shorter one, and an active window never ends.
            owner, reach = 0, None  # atom whose window reaches furthest, and where it ends
            for a in sorted(group, key=lambda x: (x.valid_from_turn, x.atom_id)):
                if owner and (reach is None or a.valid_from_turn < reach):
                    problems.append(
                        f"key {key}: atom {a.atom_id} starts at {a.valid_from_turn}, "
                        f"before atom {owner} ends"
                        + ("" if reach is None else f" at {reach}")
                    )
                if a.status == "active":
                    owner, reach = a.atom_id, None
                    continue
                end = a.valid_to_turn if a.valid_to_turn is not None else a.valid_from_turn
                if owner == 0 or (reach is not None and end >= reach):
                    owner, reach = a.atom_id, end
        return problems
