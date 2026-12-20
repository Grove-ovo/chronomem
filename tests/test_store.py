"""Unit tests for the MVCC storage engine (PRD v2.0, FR-W01 and FR-W02)."""

from __future__ import annotations

import itertools
import json
import os
import random
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import chronomem.store as store_module
import pytest
from chronomem.cli import build_parser
from chronomem.store import FTS_INDEX_VERSION, Atom, MemoryStore, TimeOrderError
from chronomem.tokenizer import fts_query, make_summary_text, normalize_tokens


@pytest.fixture()
def make_store(tmp_path):
    """A store on a fresh database, closed when the test ends."""
    stores = []

    def _make(name: str = "mem.sqlite3") -> MemoryStore:
        store = MemoryStore(str(tmp_path / name))
        stores.append(store)
        return store

    yield _make
    for store in stores:
        store.close()


def fts_hits(store: MemoryStore, text: str) -> list:
    """atom ids the full-text index returns for ``text`` (query-side normalization)."""
    rows = store._conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?",
        (fts_query(normalize_tokens(text)),),
    ).fetchall()
    return sorted(r[0] for r in rows)


# --------------------------------------------------------------------- #
# basic CRUD
# --------------------------------------------------------------------- #
def test_insert_and_get_active(tmp_path, make_store):
    store = make_store()
    atom = store.insert_atom("user", "db", "PostgreSQL", turn_id=1)
    assert isinstance(atom, Atom)
    assert atom.status == "active"
    assert atom.valid_from_turn == 1
    assert atom.valid_to_turn is None
    assert atom.value == "PostgreSQL"
    got = store.get_active("user", "db")
    assert got is not None and got.atom_id == atom.atom_id


def test_value_json_roundtrip_structured(tmp_path, make_store):
    store = make_store()
    value = {"host": "db.internal", "timeout": 30, "retries": [1, 2, 5]}
    atom = store.insert_atom("deploy", "config", value, turn_id=3)
    assert store.get_atom(atom.atom_id).value == value
    assert json.loads(atom.value_json) == value


def test_persistence_across_reopen(tmp_path):
    path = str(tmp_path / "mem.sqlite3")
    s1 = MemoryStore(path)
    a = s1.insert_atom("user", "lang", "中文回复", turn_id=2, source_turn_id="s1-t2")
    s1.close()
    s2 = MemoryStore(path)
    got = s2.get_atom(a.atom_id)
    assert got.value == "中文回复"
    assert got.source_turn_id == "s1-t2"
    s2.close()


# --------------------------------------------------------------------- #
# the core single-active invariant
# --------------------------------------------------------------------- #
def test_single_active_invariant_enforced_by_index(tmp_path, make_store):
    """A second 'active' insert for the same key must be rejected by the DB."""
    store = make_store()
    store.insert_atom("user", "db", "MySQL", turn_id=1)
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_atom("user", "db", "PostgreSQL", turn_id=2)
    # ...but a *different* key or namespace is fine
    store.insert_atom("user", "lang", "PostgreSQL", turn_id=2)
    store.insert_atom("user", "db", "MySQL", turn_id=2, namespace="other-ns")


def test_supersede_atomic_transition(tmp_path, make_store):
    store = make_store()
    old = store.insert_atom("user", "db", "MySQL", turn_id=1)
    prev, new = store.supersede("user", "db", "PostgreSQL", turn_id=2)
    assert prev.atom_id == old.atom_id
    assert prev.status == "stale" and prev.valid_to_turn == 2
    assert prev.superseded_by == new.atom_id
    assert new.supersedes == old.atom_id
    assert new.status == "active" and new.valid_from_turn == 2
    assert store.get_active("user", "db").atom_id == new.atom_id
    assert store.verify_invariants() == []


def test_supersede_without_active_degenerates_to_add(tmp_path, make_store):
    store = make_store()
    prev, new = store.supersede("user", "lang", "Python", turn_id=1)
    assert prev is None
    assert new.status == "active" and new.supersedes is None


def test_deactivate_is_idempotent_guard(tmp_path, make_store):
    """Deactivating an already-stale atom is a no-op returning None."""
    store = make_store()
    a = store.insert_atom("user", "db", "MySQL", turn_id=1)
    store.deactivate(a.atom_id, new_status="retracted", valid_to_turn=2)
    assert store.deactivate(a.atom_id, new_status="stale", valid_to_turn=3) is None
    assert store.get_atom(a.atom_id).status == "retracted"


# --------------------------------------------------------------------- #
# version chain & visibility windows
# --------------------------------------------------------------------- #
def test_version_chain_ordering(tmp_path, make_store):
    store = make_store()
    v1 = store.insert_atom("user", "editor", "vim", turn_id=1)
    _, v2 = store.supersede("user", "editor", "emacs", turn_id=4)
    _, v3 = store.supersede("user", "editor", "neovim", turn_id=7)
    # re-fetch: v1/v2 were closed by later supersedes after they were returned
    v1 = store.get_atom(v1.atom_id)
    v2 = store.get_atom(v2.atom_id)

    versions = store.versions("user", "editor")
    assert [a.atom_id for a in versions] == [v1.atom_id, v2.atom_id, v3.atom_id]
    assert [a.status for a in versions] == ["stale", "stale", "active"]
    # bidirectional chain
    assert v2.supersedes == v1.atom_id and v1.superseded_by == v2.atom_id
    assert v3.supersedes == v2.atom_id and v2.superseded_by == v3.atom_id


def test_snapshot_as_of_visibility_windows(tmp_path, make_store):
    store = make_store()
    v1 = store.insert_atom("user", "editor", "vim", turn_id=1)
    store.deactivate(v1.atom_id, new_status="stale", valid_to_turn=4, superseded_by=None)
    store.insert_atom("user", "editor", "emacs", turn_id=4, supersedes=v1.atom_id)

    # at turn 2 the world still used vim
    snap2 = [a for a in store.snapshot_as_of(2) if a.key == ("default", "user", "editor")]
    assert [a.value for a in snap2] == ["vim"]
    # at turn 5 emacs is live
    snap5 = [a for a in store.snapshot_as_of(5) if a.key == ("default", "user", "editor")]
    assert [a.value for a in snap5] == ["emacs"]
    # boundary: valid_to_turn is exclusive — at turn 4 vim is already gone
    snap4 = [a for a in store.snapshot_as_of(4) if a.key == ("default", "user", "editor")]
    assert [a.value for a in snap4] == ["emacs"]
    # nothing existed before turn 1
    assert [a for a in store.snapshot_as_of(0) if a.key == ("default", "user", "editor")] == []


def test_retract_and_drift_statuses(tmp_path, make_store):
    store = make_store()
    a = store.insert_atom("user", "refunded", True, turn_id=1)
    store.deactivate(a.atom_id, new_status="retracted", valid_to_turn=3)
    b = store.insert_atom("deploy", "cfg", {"timeout": 5}, turn_id=2)
    store.deactivate(b.atom_id, new_status="anchor_drifted", valid_to_turn=5)
    assert store.get_atom(a.atom_id).status == "retracted"
    assert store.get_atom(b.atom_id).status == "anchor_drifted"
    assert store.verify_invariants() == []
    # retracted atom is invisible in the *current* active set...
    assert store.get_active("user", "refunded") is None
    # ...and in the as-of snapshot after its window closed
    assert all(x.key != ("default", "user", "refunded") for x in store.snapshot_as_of(4))


# --------------------------------------------------------------------- #
# randomized stress: invariant must survive arbitrary op sequences
# --------------------------------------------------------------------- #
def test_random_op_sequence_preserves_invariants(tmp_path, make_store):
    """Seeded random ADD/SUPERSEDE/RETRACT/DRIFT storm — invariant always holds."""
    rng = random.Random(20261110)
    store = make_store()
    live_ids: dict = {}

    for turn in range(1, 501):
        ns = f"ns{rng.randint(0, 2)}"
        ent, slot = f"ent{rng.randint(0, 9)}", f"slot{rng.randint(0, 5)}"
        key = (ns, ent, slot)
        op = rng.choices(["add", "overwrite", "retract", "drift"],
                         weights=[4, 4, 1, 1])[0]
        live = live_ids.get(key)

        if live is None:
            atom = store.insert_atom(ent, slot, f"val{turn}", turn_id=turn,
                                     namespace=ns)
        elif op == "retract":
            store.deactivate(live, new_status="retracted", valid_to_turn=turn)
            atom = None
        elif op == "drift":
            store.deactivate(live, new_status="anchor_drifted", valid_to_turn=turn)
            atom = None
        else:  # add/overwrite on a live key -> atomic supersede
            _, atom = store.supersede(ent, slot, f"val{turn}", turn_id=turn,
                                      namespace=ns)

        live_ids[key] = atom.atom_id if atom is not None else None
        # invariant checked after EVERY operation
        assert store.verify_invariants() == []

    # DB-level re-check: partial unique index agrees with verify_invariants
    for key in {a.key for a in store.all_atoms()}:
        nns, nent, nslot = key
        n_active = len([x for x in store.versions(nent, nslot, namespace=nns)
                        if x.status == "active"])
        assert n_active <= 1


def test_chain_integrity_after_heavy_overwrites(tmp_path, make_store):
    store = make_store()
    for i in range(60):
        store.supersede("proj", "branch", f"feat/{i}", turn_id=i + 1)
    chain = store.versions("proj", "branch")
    assert len(chain) == 60
    for prev, nxt in itertools.pairwise(chain):
        assert prev.superseded_by == nxt.atom_id
        assert nxt.supersedes == prev.atom_id
        assert prev.valid_to_turn == nxt.valid_from_turn
    assert chain[-1].status == "active"
    assert store.verify_invariants() == []


# --------------------------------------------------------------------- #
# thread-safety: concurrent writers must never break the invariant
# --------------------------------------------------------------------- #
def test_concurrent_writers_keep_single_active(tmp_path, make_store):
    """Six threads supersede the same key, drawing turns from one counter.

    A writer whose turn was overtaken by a later write gets TimeOrderError and
    draws again, which is what a caller is expected to do.
    """
    store = make_store()
    errors: list = []
    turns = itertools.count(1)
    turn_lock = threading.Lock()

    def next_turn() -> int:
        with turn_lock:
            return next(turns)

    def writer(tid: int) -> None:
        done = 0
        while done < 20 and not errors:
            turn = next_turn()
            try:
                store.supersede("shared", "lock", f"t{tid}-{done}", turn_id=turn)
                done += 1
            except TimeOrderError:
                pass  # a later turn was written first: draw a fresh one
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert store.verify_invariants() == []
    chain = store.versions("shared", "lock")
    assert len(chain) == 6 * 20
    # the timeline of the key moved forward even though writers interleaved
    assert [a.valid_from_turn for a in chain] == sorted(a.valid_from_turn for a in chain)
    actives = [a for a in chain if a.status == "active"]
    assert len(actives) == 1
    # every version is bidirectionally linked
    linked = {a.supersedes for a in chain} | {a.superseded_by for a in chain}
    assert all(a.atom_id in linked or a.supersedes is None for a in chain)
    store.close()


# --------------------------------------------------------------------- #
# time axis: versions of one key form a forward, non-overlapping timeline
# --------------------------------------------------------------------- #
def test_new_version_may_not_start_in_the_past(tmp_path, make_store):
    store = make_store()
    store.insert_atom("user", "db", "MySQL", turn_id=5)
    for write in (
        lambda: store.insert_atom("user", "db", "PostgreSQL", turn_id=4),
        lambda: store.supersede("user", "db", "PostgreSQL", turn_id=4),
    ):
        with pytest.raises(TimeOrderError, match="turn 4 is earlier than turn 5"):
            write()
    # the rejected writes left nothing behind
    assert store.count() == 1
    assert store.get_active("user", "db").value == "MySQL"
    assert store.verify_invariants() == []
    # the timeline is per key: another key may start earlier
    store.insert_atom("user", "lang", "Python", turn_id=1)
    assert store.count() == 2


def test_handover_at_the_same_turn_is_allowed(tmp_path, make_store):
    """Two statements about one key in one turn: the later one wins."""
    store = make_store()
    v1 = store.insert_atom("user", "db", "MySQL", turn_id=3)
    _, v2 = store.supersede("user", "db", "PostgreSQL", turn_id=3)
    assert store.get_atom(v1.atom_id).valid_to_turn == 3
    assert v2.valid_from_turn == 3
    assert store.verify_invariants() == []
    assert [a.value for a in store.snapshot_as_of(3)] == ["PostgreSQL"]


def test_retracted_key_may_not_be_rewritten_before_its_retraction(tmp_path, make_store):
    store = make_store()
    active = store.insert_atom("user", "plan", "pro", turn_id=1)
    store.deactivate(active.atom_id, new_status="retracted", valid_to_turn=8)
    with pytest.raises(TimeOrderError, match="turn 7 is earlier than turn 8"):
        store.insert_atom("user", "plan", "team", turn_id=7)
    # starting exactly where the closed window ends is fine: [1, 8) and [8, ∞)
    store.insert_atom("user", "plan", "team", turn_id=8)
    assert store.verify_invariants() == []
    assert [a.value for a in store.snapshot_as_of(7)] == ["pro"]
    assert [a.value for a in store.snapshot_as_of(8)] == ["team"]


def test_deactivate_may_not_end_before_the_version_started(tmp_path, make_store):
    store = make_store()
    atom = store.insert_atom("user", "db", "MySQL", turn_id=5)
    with pytest.raises(TimeOrderError):
        store.deactivate(atom.atom_id, new_status="retracted", valid_to_turn=4)
    assert store.get_atom(atom.atom_id).status == "active"


def test_verify_invariants_reports_an_inverted_window(tmp_path, make_store):
    store = make_store()
    store.insert_atom("user", "db", "MySQL", turn_id=5)
    # only raw SQL can produce this; the write path rejects it
    with store._transaction() as conn:
        conn.execute(
            "UPDATE memory_atoms SET status = 'retracted', valid_to_turn = 3"
        )
    assert any("window is inverted" in p for p in store.verify_invariants())


def test_verify_invariants_reports_overlapping_windows(tmp_path):
    store = MemoryStore(str(tmp_path / "overlap.sqlite3"))
    with store._transaction() as conn:
        for status, start, end in (("retracted", 1, 6), ("stale", 4, 9)):
            conn.execute(
                "INSERT INTO memory_atoms (entity, slot, value_json, status,"
                " valid_from_turn, valid_to_turn)"
                " VALUES ('user', 'db', '\"x\"', ?, ?, ?)",
                (status, start, end),
            )
    problems = store.verify_invariants()
    assert problems == ["key ('default', 'user', 'db'): atom 2 starts at 4, "
                        "before atom 1 ends at 6"]
    store.close()


# --------------------------------------------------------------------- #
# full-text index: owned by the store, covers every version
# --------------------------------------------------------------------- #
def test_retrieval_text_is_derived_on_write(tmp_path, make_store):
    store = make_store()
    atom = store.insert_atom("user", "db", "PostgreSQL 数据库", turn_id=1)
    assert atom.summary_text == make_summary_text("user", "db", "PostgreSQL 数据库")
    _, merged = store.supersede("deploy", "cfg", {"timeout": 30}, turn_id=2)
    assert merged.summary_text == make_summary_text("deploy", "cfg", {"timeout": 30})
    # an explicit retrieval text is kept, never overwritten
    custom = store.insert_atom("user", "lang", "x", turn_id=3, summary_text="别名 rust")
    assert custom.summary_text == "别名 rust"


def test_every_version_is_findable_through_the_index(tmp_path, make_store):
    """Row-by-row reconciliation: each atom's own text must lead back to it."""
    store = make_store()
    store.insert_atom("user", "db", "mysql", turn_id=1)
    store.supersede("user", "db", "postgres", turn_id=2)
    current = store.get_active("user", "db")
    store.deactivate(current.atom_id, new_status="retracted", valid_to_turn=3)
    for i in range(30):
        store.insert_atom("svc", f"s{i}", {"region": f"r{i}", "retries": i},
                          turn_id=1, namespace=f"ns{i % 3}")
    atoms = store.all_atoms()
    assert len(atoms) == 32
    for atom in atoms:
        assert atom.atom_id in fts_hits(store, atom.summary_text), atom


def test_triggers_keep_the_index_in_sync_without_ghost_terms(tmp_path, make_store):
    store = make_store()
    atom = store.insert_atom("user", "db", "redis", turn_id=1)
    assert fts_hits(store, "redis") == [atom.atom_id]
    with store._transaction() as conn:
        conn.execute("UPDATE memory_atoms SET summary_text = ?"
                     " WHERE atom_id = ?",
                     (make_summary_text("user", "db", "postgres"), atom.atom_id))
    # the old term is gone and the new one is found. INSERT OR REPLACE on the
    # index would have left 'redis' behind.
    assert fts_hits(store, "redis") == []
    assert fts_hits(store, "postgres") == [atom.atom_id]
    with store._transaction() as conn:
        conn.execute("DELETE FROM memory_atoms WHERE atom_id = ?", (atom.atom_id,))
    assert fts_hits(store, "postgres") == []


def test_index_covers_expired_and_retracted_versions(tmp_path, make_store):
    """Time travel and abstention notices have to recall these."""
    store = make_store()
    v1 = store.insert_atom("user", "db", "mysql", turn_id=1)
    v2 = store.supersede("user", "db", "postgres", turn_id=2)[1]
    store.deactivate(v2.atom_id, new_status="retracted", valid_to_turn=3)
    assert fts_hits(store, "mysql") == [v1.atom_id]
    assert fts_hits(store, "postgres") == [v2.atom_id]
    assert fts_hits(store, "user") == [v1.atom_id, v2.atom_id]


# schema as v0.1 wrote it: no meta table, no sync triggers, and the retrieval
# text lives only in the index (memory_atoms.summary_text stayed empty)
V0_1_SCHEMA = """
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
CREATE UNIQUE INDEX IF NOT EXISTS uq_one_active_per_key
    ON memory_atoms (namespace, entity, slot) WHERE status = 'active';
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    summary_text,
    content='memory_atoms',
    content_rowid='atom_id',
    tokenize='unicode61'
);
"""


def make_v0_1_database(path: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(V0_1_SCHEMA)
    rows = [("mysql", "stale", 1, 4), ("postgres", "active", 4, None)]
    for value, status, start, end in rows:
        cur = conn.execute(
            "INSERT INTO memory_atoms (entity, slot, value_json, status,"
            " valid_from_turn, valid_to_turn) VALUES ('user', 'db', ?, ?, ?, ?)",
            (json.dumps(value), status, start, end),
        )
        conn.execute(
            "INSERT INTO memory_fts(rowid, summary_text) VALUES (?, ?)",
            (cur.lastrowid, make_summary_text("user", "db", value)),
        )
    conn.commit()
    conn.close()


def test_v0_1_database_is_upgraded_on_first_open(tmp_path):
    path = str(tmp_path / "v01.sqlite3")
    make_v0_1_database(path)
    probe = sqlite3.connect(path)
    assert [r[0] for r in probe.execute("SELECT summary_text FROM memory_atoms")] == ["", ""]

    store = MemoryStore(path)
    assert [a.summary_text for a in store.versions("user", "db")] == [
        make_summary_text("user", "db", "mysql"),
        make_summary_text("user", "db", "postgres"),
    ]
    assert fts_hits(store, "mysql") == [1]
    assert fts_hits(store, "postgres") == [2]
    triggers = {r[0] for r in store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert triggers == {"memory_atoms_fts_ai", "memory_atoms_fts_ad", "memory_atoms_fts_au"}
    # the upgrade runs once: later opens keep retrieval text as it was written
    with store._transaction() as conn:
        conn.execute("UPDATE memory_atoms SET summary_text = '自定义'"
                     " WHERE atom_id = 2")
    store.close()

    store = MemoryStore(path)
    assert store.get_atom(2).summary_text == "自定义"
    assert store._meta_get("fts_index_version") == str(FTS_INDEX_VERSION)
    assert store.verify_invariants() == []
    store.close()
    probe.close()


def test_index_is_rebuilt_when_the_recorded_version_differs(tmp_path, make_store):
    store = make_store()
    atom = store.insert_atom("user", "db", "redis", turn_id=1)
    # simulate index damage from a writer that bypassed the store
    with store._transaction() as conn:
        conn.execute(
            "INSERT INTO memory_fts(memory_fts, rowid, summary_text)"
            " VALUES ('delete', ?, ?)", (atom.atom_id, atom.summary_text))
        conn.execute("UPDATE meta SET value = '0'")
    assert fts_hits(store, "redis") == []
    store.close()

    store = MemoryStore(store.db_path)
    assert fts_hits(store, "redis") == [atom.atom_id]
    store.close()


def test_rebuild_clears_orphaned_index_entries(tmp_path, make_store):
    """An index entry whose content row is gone must not survive a rebuild."""
    store = make_store()
    store.insert_atom("user", "db", "redis", turn_id=1)
    with store._transaction() as conn:
        conn.execute("DROP TRIGGER memory_atoms_fts_ad")
        conn.execute("DELETE FROM memory_atoms")
    assert fts_hits(store, "redis") == [1]  # the orphan
    assert store.rebuild_fts_index() == 0
    assert fts_hits(store, "redis") == []


def test_missing_fts5_is_reported(monkeypatch, tmp_path):
    class WithoutFts5(sqlite3.Connection):
        def executescript(self, sql_script):
            raise sqlite3.OperationalError("no such module: fts5")

    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect",
                        lambda *a, **k: real_connect(*a, factory=WithoutFts5, **k))
    with pytest.raises(RuntimeError, match="FTS5"):
        MemoryStore(str(tmp_path / "x.db"))


# --------------------------------------------------------------------- #
# single-machine multi-process safety (PRD FR-O02)
# --------------------------------------------------------------------- #
def test_default_database_path_matches_the_cli():
    """The library and the command line must agree on where the default lives."""
    assert store_module._DEFAULT_DB == "chronomem.db"
    assert build_parser().get_default("db") == "chronomem.db"


def test_database_uses_wal_and_is_self_contained_after_close(tmp_path):
    path = str(tmp_path / "mem.sqlite3")
    store = MemoryStore(path)
    mode = str(store._conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    assert mode == "wal"
    store.insert_atom("user", "db", "MySQL", turn_id=1)
    assert os.path.exists(path + "-wal")
    store.close()
    # checkpointed on close: no sidecar files are needed to read the database
    assert not os.path.exists(path + "-wal")
    assert not os.path.exists(path + "-shm")
    reopened = MemoryStore(path)
    assert reopened.count() == 1
    reopened.close()


def test_write_waits_for_a_lock_held_by_another_connection(tmp_path):
    path = str(tmp_path / "mem.sqlite3")
    store = MemoryStore(path)
    other = sqlite3.connect(path, timeout=30)
    other.execute("BEGIN IMMEDIATE")  # stands in for another process writing
    finished = threading.Event()

    def write():
        store.insert_atom("user", "db", "MySQL", turn_id=1)
        finished.set()

    worker = threading.Thread(target=write)
    worker.start()
    assert not finished.wait(0.3)  # still waiting for the lock
    other.commit()
    assert finished.wait(30)
    worker.join()
    assert store.count() == 1
    other.close()
    store.close()


def test_gives_up_when_the_write_lock_is_never_released(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "_BUSY_TIMEOUT_MS", 100)
    monkeypatch.setattr(store_module, "_TXN_ATTEMPTS", 3)
    monkeypatch.setattr(store_module, "_TXN_BACKOFF_S", 0.01)
    path = str(tmp_path / "mem.sqlite3")
    store = MemoryStore(path)
    other = sqlite3.connect(path, timeout=30)
    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        store.insert_atom("user", "db", "MySQL", turn_id=1)
    other.rollback()
    # the failure left no half-written state, and the store is usable again
    assert store.count() == 0
    store.insert_atom("user", "db", "MySQL", turn_id=1)
    assert store.count() == 1
    other.close()
    store.close()


_CHILD_WRITER = """
import sys, time
from chronomem.store import MemoryStore

db, worker, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
store = MemoryStore(db)
for i in range(n):
    # hold the write lock for a moment so that the processes really collide
    with store._transaction():
        time.sleep(0.01)
    store.insert_atom(f"worker{worker}", f"slot{i}", {"i": i}, turn_id=i + 1,
                      namespace="proc")
store.close()
"""


def _child_env():
    """The environment of a child process that imports ChronoMem from the checkout."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root)] + [p for p in [env.get("PYTHONPATH")] if p])
    return env


def test_two_processes_write_the_same_database(tmp_path):
    """Each client of the engine is its own process; writers queue, not fail."""
    db = str(tmp_path / "shared.db")
    children = [
        subprocess.Popen([sys.executable, "-c", _CHILD_WRITER, db, str(w), "25"],
                         env=_child_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for w in range(4)
    ]
    for child in children:
        _, err = child.communicate(timeout=120)
        assert child.returncode == 0, err.decode()

    store = MemoryStore(db)
    assert store.count() == 4 * 25
    assert {a.namespace for a in store.all_atoms()} == {"proc"}
    assert len({(a.entity, a.slot) for a in store.all_atoms()}) == 4 * 25
    assert store.verify_invariants() == []
    assert all(a.atom_id in fts_hits(store, a.slot) for a in store.all_atoms())
    store.close()


# --------------------------------------------------------------------- #
# crash safety: a process killed outright, so nothing runs on the way out.
# POSIX has SIGKILL for that; Windows has not, and os.kill() there ends the
# process with the exit code it is given.
# --------------------------------------------------------------------- #
_CRASH_AFTER_COMMITS = """
import os, signal, sys
from chronomem.store import MemoryStore

db, rows = sys.argv[1], int(sys.argv[2])
store = MemoryStore(db)
for i in range(rows):
    store.insert_atom(f"survivor{i}", "kept", {"i": i}, turn_id=i + 1)
os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))  # committed, never checkpointed
"""

_CRASH_MID_TRANSACTION = """
import os, signal, sys
from chronomem.store import MemoryStore

db, rows = sys.argv[1], int(sys.argv[2])
store = MemoryStore(db)
conn = store._conn
conn.execute("BEGIN IMMEDIATE")
conn.execute("PRAGMA cache_size = 8")  # a tiny page cache: the transaction spills to disk
conn.executemany(
    "INSERT INTO memory_atoms"
    " (entity, slot, value_json, summary_text, status, valid_from_turn)"
    " VALUES (?, 'halfwritten', ?, ?, 'active', ?)",
    [(f"victim{i}", f'"half written {i}"', f"half written {i}", 100 + i)
     for i in range(rows)])
assert os.path.getsize(db + "-wal") > 0, "nothing reached the log"
os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))  # dies with the transaction open
"""


def _die(script: str, db: str, rows: int) -> None:
    done = subprocess.run([sys.executable, "-c", script, db, str(rows)],
                          env=_child_env(), capture_output=True, text=True, timeout=120)
    # killed, not returned: -9 on POSIX, 9 on Windows
    assert done.returncode in (-9, 9), done.stderr


def test_committed_writes_survive_a_process_that_is_killed(tmp_path):
    """What was committed is still there after the crash, index included,
    although the process never closed the store or checkpointed the log."""
    db = str(tmp_path / "crash.db")
    _die(_CRASH_AFTER_COMMITS, db, rows=40)
    assert os.path.getsize(db + "-wal") > 0

    store = MemoryStore(db)
    assert store.count() == 40
    assert store.get_active("survivor7", "kept").value == {"i": 7}
    assert store.verify_invariants() == []
    assert all(a.atom_id in fts_hits(store, a.entity) for a in store.all_atoms())
    store.close()
    assert not os.path.exists(db + "-wal")


def test_a_transaction_cut_off_by_a_kill_leaves_nothing_behind(tmp_path):
    """The uncommitted pages are on disk when the process dies. None of them
    becomes visible, the earlier rows are intact, and the store keeps working."""
    db = str(tmp_path / "crash.db")
    store = MemoryStore(db)
    for i in range(3):
        store.insert_atom("user", f"slot{i}", f"kept {i}", turn_id=i + 1)
    store.close()

    _die(_CRASH_MID_TRANSACTION, db, rows=400)
    assert os.path.getsize(db + "-wal") > 0

    store = MemoryStore(db)
    assert store.count() == 3
    assert store.get_active("victim5", "halfwritten") is None
    assert fts_hits(store, "half written") == []
    assert store.verify_invariants() == []
    store.insert_atom("user", "after", "written after the crash", turn_id=10)
    assert store.count() == 4
    assert store.verify_invariants() == []
    store.close()


# --------------------------------------------------------------------- #
# the invariant checker: every rule, made to fire by a write that bypassed the store
# --------------------------------------------------------------------- #
def superseded_chain(store: MemoryStore) -> None:
    """v1 (turns 1 to 3, stale) superseded by v2 (active from turn 4)."""
    store.insert_atom("user", "db", "MySQL", turn_id=1)
    store.supersede("user", "db", "PostgreSQL", turn_id=4)
    assert store.verify_invariants() == []


@pytest.mark.parametrize(("sql", "expected"), [
    ("UPDATE memory_atoms SET supersedes = 99 WHERE atom_id = 2",
     ["atom 2: supersedes missing atom 99"]),
    ("UPDATE memory_atoms SET superseded_by = NULL WHERE atom_id = 1",
     ["atom 2: supersedes 1 but 1.superseded_by=None"]),
    ("UPDATE memory_atoms SET superseded_by = 99 WHERE atom_id = 1",
     ["atom 1: superseded_by missing atom 99",
      "atom 2: supersedes 1 but 1.superseded_by=99"]),
    ("UPDATE memory_atoms SET supersedes = NULL WHERE atom_id = 2",
     ["atom 1: superseded_by 2 but 2.supersedes=None"]),
    ("UPDATE memory_atoms SET status = 'retracted' WHERE atom_id = 1",
     ["atom 2: supersedes 1 whose status is retracted (expected stale)",
      "atom 1: status=retracted must not have superseded_by set"]),
    ("UPDATE memory_atoms SET valid_to_turn = 5 WHERE atom_id = 1",
     ["atom 2: valid_from_turn=4 but predecessor 1 closed at valid_to_turn=5",
      "atom 2 starts at 4, before atom 1 ends at 5"]),
    ("UPDATE memory_atoms SET valid_to_turn = NULL WHERE atom_id = 1",
     ["atom 1: stale but valid_to_turn is NULL"]),
])
def test_verify_invariants_reports_a_broken_chain(make_store, sql, expected):
    store = make_store()
    superseded_chain(store)
    # the foreign keys on supersedes and superseded_by already block two of
    # these writes; a writer that bypassed the store may not have them on
    store._conn.execute("PRAGMA foreign_keys = OFF")
    try:
        with store._transaction() as conn:
            conn.execute(sql)
        problems = store.verify_invariants()
    finally:
        store._conn.execute("PRAGMA foreign_keys = ON")
    for text in expected:
        assert any(text in p for p in problems), (text, problems)


def test_verify_invariants_reports_two_active_versions(make_store):
    store = make_store()
    superseded_chain(store)
    with store._transaction() as conn:  # dropping the index is what makes this possible
        conn.execute("DROP INDEX uq_one_active_per_key")
        conn.execute("UPDATE memory_atoms SET status = 'active' WHERE atom_id = 1")
    problems = store.verify_invariants()
    assert "key ('default', 'user', 'db'): 2 active atoms [1, 2]" in problems
    assert "atom 1: active but valid_to_turn=4" in problems


def insert_closed(store: MemoryStore, start: int, end: int) -> None:
    with store._transaction() as conn:
        conn.execute(
            "INSERT INTO memory_atoms (entity, slot, value_json, status,"
            " valid_from_turn, valid_to_turn) VALUES ('user', 'db', '\"x\"',"
            " 'retracted', ?, ?)", (start, end))


def test_verify_invariants_reports_a_version_inside_an_active_window(make_store):
    store = make_store()
    store.insert_atom("user", "db", "MySQL", turn_id=1)  # active from turn 1, never ends
    insert_closed(store, 3, 5)
    assert store.verify_invariants() == [
        "key ('default', 'user', 'db'): atom 2 starts at 3, before atom 1 ends"]


def test_verify_invariants_reports_an_overlap_hidden_behind_a_shorter_window(make_store):
    store = make_store()
    for start, end in ((1, 10), (2, 3), (4, 9)):
        insert_closed(store, start, end)
    assert store.verify_invariants() == [
        "key ('default', 'user', 'db'): atom 2 starts at 2, before atom 1 ends at 10",
        "key ('default', 'user', 'db'): atom 3 starts at 4, before atom 1 ends at 10",
    ]


def test_invalid_statuses_are_rejected_before_touching_the_database(make_store):
    store = make_store()
    with pytest.raises(ValueError, match="invalid status"):
        store.insert_atom("user", "db", "x", turn_id=1, status="forgotten")
    with pytest.raises(ValueError, match="must not be 'active'"):
        store.deactivate(1, new_status="active", valid_to_turn=2)
    assert store.count() == 0


def test_snapshot_can_be_limited_to_one_entity(make_store):
    store = make_store()
    store.insert_atom("user", "db", "MySQL", turn_id=1)
    store.insert_atom("svc", "db", "Redis", turn_id=1)
    assert [a.entity for a in store.snapshot_as_of(5, entity="svc")] == ["svc"]


def test_atom_views():
    store = MemoryStore(":memory:")
    closed = store.insert_atom("user", "db", "MySQL", turn_id=1)
    store.supersede("user", "db", "PostgreSQL", turn_id=4)
    closed = store.get_atom(closed.atom_id)
    assert closed.is_live_at is False
    assert closed.valid_at_turn(3) and not closed.valid_at_turn(4) and not closed.valid_at_turn(0)
    assert closed.as_dict()["value_json"] == '"MySQL"'
    assert store.get_active("user", "db").is_live_at is True
    store.close()


def test_close_is_safe_to_repeat(make_store):
    store = make_store()
    store.close()
    store.close()


def test_errors_other_than_a_busy_database_are_not_retried(make_store, monkeypatch):
    store = make_store()
    real = store._conn

    class FailingBegin:
        def execute(self, sql, *args):
            if sql.startswith("BEGIN"):
                raise sqlite3.OperationalError("disk I/O error")
            return real.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(store, "_conn", FailingBegin())
    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        store.insert_atom("user", "db", "MySQL", turn_id=1)
    assert store.count() == 0


def test_other_open_errors_are_not_disguised_as_a_missing_fts5(tmp_path, monkeypatch):
    class Broken(sqlite3.Connection):
        def executescript(self, sql_script):
            raise sqlite3.OperationalError("disk I/O error")

    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect",
                        lambda *a, **k: real_connect(*a, factory=Broken, **k))
    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        MemoryStore(str(tmp_path / "x.db"))
