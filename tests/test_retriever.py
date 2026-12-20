"""Unit tests for the temporal-aware hybrid retriever (PRD v2.0, FR-R01 and FR-R02)."""

from __future__ import annotations

import dataclasses
import sqlite3

import pytest
from chronomem.anchor_watcher import AnchorWatcher
from chronomem.resolver import ConflictResolver
from chronomem.retriever import (
    Retriever,
    flatten_value,
    make_summary_text,
)
from chronomem.store import MemoryStore
from chronomem.tokenizer import (
    fts_query,
    light_stem,
    normalize_tokens,
    tokens_to_text,
)


@pytest.fixture()
def env(tmp_path):
    store = MemoryStore(str(tmp_path / "mem.sqlite3"))
    resolver = ConflictResolver(store)
    retriever = Retriever(store)
    # nothing to hook in here: the store indexes every written version itself
    yield store, resolver, retriever
    store.close()


def seed(env):
    _, mem, _ = env
    mem.write("user", "db", "PostgreSQL", turn_id=2,
              summary_text=make_summary_text("user", "db", "PostgreSQL 数据库"))
    mem.write("user", "editor", "neovim", turn_id=3,
              summary_text=make_summary_text("user", "editor", "neovim 编辑器"))
    mem.write("svc", "refund", {"window_days": 7, "mode": "full"}, turn_id=4,
              summary_text=make_summary_text(
                  "svc", "refund", "退款规则 七天内全额退款 window_days 7 full"))


def fts_ids(store, text: str) -> list:
    """What the full-text index alone returns for ``text``."""
    rows = store._conn.execute(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?",
        (fts_query(normalize_tokens(text)),),
    ).fetchall()
    return sorted(r[0] for r in rows)


# --------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------- #
def test_chinese_bigram_tokenization():
    tokens = normalize_tokens("退款规则")
    assert tokens == ["退款", "款规", "规则"]


def test_mixed_cjk_latin_tokenization():
    tokens = normalize_tokens("使用PostgreSQL部署")
    assert "使用" in tokens and "postgresql" in tokens and "部署" in tokens


def test_light_stem_pairs():
    assert light_stem("deploying") == "deploy"
    assert light_stem("deployed") == "deploy"
    assert light_stem("running") == "run"
    assert light_stem("dogs") == "dog"
    assert light_stem("process") == "process"


def test_stemmed_query_matches_stemmed_index():
    # identical pipeline on both sides => stemmed forms intersect
    doc = tokens_to_text(normalize_tokens("we deploy the service to staging"))
    q = normalize_tokens("deploying services")
    assert "deploy" in doc.split()
    assert "deploy" in q


def test_fts_query_quoting():
    assert fts_query(["退款", "deploy"]) == '"退款" OR "deploy"'


def test_flatten_value():
    assert flatten_value({"a": 1, "b": [2, "x"]}) == "a 1 b 2 x"
    assert flatten_value("plain") == "plain"


# --------------------------------------------------------------------- #
# current-state retrieval
# --------------------------------------------------------------------- #
def test_chinese_query_finds_bigram_match(env):
    _, _, retriever = env
    seed(env)
    result = retriever.retrieve_current("退款规则是什么")
    assert result.results, "expected FTS hits for Chinese bigram query"
    top = result.top.atom
    assert top.entity == "svc" and top.slot == "refund"
    assert result.poisoning_ratio == 0.0


def test_hard_filter_excludes_stale_versions(env):
    _, mem, retriever = env
    seed(env)
    mem.write("user", "db", "SQLite", turn_id=6,
              summary_text=make_summary_text("user", "db", "SQLite 数据库"))
    result = retriever.retrieve_current("数据库 db")
    values = [s.atom.value for s in result.results]
    assert "PostgreSQL" not in values  # stale version must never surface
    assert values[0] == "SQLite"
    assert all(s.atom.status == "active" for s in result.results)


def test_retracted_slot_surfaces_notice_not_result(env):
    _, mem, retriever = env
    seed(env)
    mem.retract("svc", "refund", turn_id=8)
    result = retriever.retrieve_current("退款规则 refund")
    assert result.results == []  # no active atom for that slot
    assert any(n["type"] == "retracted" and n["entity"] == "svc"
               for n in result.notices)


def test_anchor_drifted_slot_surfaces_notice(env, tmp_path):
    store, _, retriever = env
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "payment.py").write_text("def run():\n    return 1\n")
    watcher = AnchorWatcher(store)
    atom = watcher.bind("proj", "payhook", {"entry": "run"}, turn_id=2,
                        anchor_path="payment.py", workspace_root=workspace)
    retriever.index_atom(atom)
    (workspace / "payment.py").write_text("def run():\n    return 2\n")
    watcher.verify_anchors(workspace)

    result = retriever.retrieve_current("payhook 支付钩子")
    assert result.results == []
    assert any(n["type"] == "anchor_drifted" and n["atom_id"] == atom.atom_id
               for n in result.notices)


def test_never_mentioned_slot_abstains_silently(env):
    _, _, retriever = env
    seed(env)
    result = retriever.retrieve_current("kubernetes 集群配置")
    assert result.results == []
    assert result.notices == []


def test_key_match_boost_ranks_exact_slot_first(env):
    _, mem, retriever = env
    seed(env)
    mem.write("user", "db_backup", "nightly", turn_id=5,
              summary_text=make_summary_text("user", "db_backup", "nightly backup db 数据库"))
    result = retriever.retrieve_current("user db")
    assert result.top.atom.slot == "db"
    assert "key_match" in result.top.match_reasons


# --------------------------------------------------------------------- #
# time travel
# --------------------------------------------------------------------- #
def test_as_of_returns_exact_historical_state(env):
    _, mem, retriever = env
    mem.write("user", "db", "MySQL", turn_id=1,
              summary_text=make_summary_text("user", "db", "MySQL"))
    mem.write("user", "db", "PostgreSQL", turn_id=4,
              summary_text=make_summary_text("user", "db", "PostgreSQL"))
    mem.write("user", "db", "SQLite", turn_id=7,
              summary_text=make_summary_text("user", "db", "SQLite"))

    for turn, expected in [(0, []), (1, "MySQL"), (3, "MySQL"),
                           (4, "PostgreSQL"), (6, "PostgreSQL"), (7, "SQLite"),
                           (99, "SQLite")]:
        snap = retriever.retrieve_as_of(turn, namespace="default")
        if expected == []:
            assert snap.results == []
        else:
            assert [s.atom.value for s in snap.results if s.atom.slot == "db"] == [expected]
            assert all(s.match_reasons == ("snapshot",) for s in snap.results)


def test_as_of_query_reaches_expired_versions(env):
    """The index covers every version, so time travel can rank by relevance."""
    _, mem, retriever = env
    mem.write("user", "db", "MySQL", turn_id=1)
    mem.write("user", "db", "PostgreSQL", turn_id=4)
    before = retriever.retrieve_as_of(3, "数据库 mysql")
    assert [s.atom.value for s in before.results] == ["MySQL"]
    assert "as_of" in before.top.match_reasons
    assert retriever.retrieve_as_of(4, "数据库 mysql").results == []


def test_as_of_listing_can_be_limited_to_named_keys(env):
    _, mem, retriever = env
    mem.write("user", "db", "MySQL", turn_id=1)
    mem.write("user", "plan", "pro", turn_id=2)
    mem.write("svc", "cfg", {"a": 1}, turn_id=2)
    listed = retriever.retrieve_as_of(3, entity="user")
    assert [(s.atom.entity, s.atom.slot) for s in listed.results] == [
        ("user", "db"), ("user", "plan")]
    one = retriever.retrieve_as_of(3, entity="user", slot="plan")
    assert [(s.atom.entity, s.atom.slot, s.atom.value) for s in one.results] == [
        ("user", "plan", "pro")]
    assert retriever.retrieve_as_of(3, entity="ghost").results == []
    assert len(retriever.retrieve_as_of(3).results) == 3


def test_a_named_key_is_not_told_about_other_keys(env):
    _, mem, retriever = env
    mem.write("user", "db", "PostgreSQL", turn_id=1)
    mem.write("user", "plan", "pro", turn_id=2)
    mem.retract("user", "plan", turn_id=3)
    asked = retriever.retrieve_current("user", entity="user", slot="db")
    assert [s.atom.value for s in asked.results] == ["PostgreSQL"]
    assert asked.notices == []  # user/plan was not asked about
    # without the key, a matching retired slot is still flagged
    flagged = retriever.retrieve_current("user")
    assert [s.atom.value for s in flagged.results] == ["PostgreSQL"]
    assert [n["slot"] for n in flagged.notices] == ["plan"]
    retired = retriever.retrieve_current("user", entity="user", slot="plan")
    assert [n["slot"] for n in retired.notices] == ["plan"]
    # entity and slot rank the named key higher; they do not hide other
    # active memories that match the query
    assert [s.atom.slot for s in retired.results] == ["db"]


def test_as_of_with_query_ranks_snapshot(env):
    _, mem, retriever = env
    mem.write("user", "db", "MySQL", turn_id=1,
              summary_text=make_summary_text("user", "db", "MySQL"))
    mem.write("user", "editor", "vim", turn_id=2,
              summary_text=make_summary_text("user", "editor", "vim"))
    snap = retriever.retrieve_as_of(2, "数据库 db")
    assert snap.top.atom.slot == "db"
    assert snap.top.atom.value == "MySQL"


def test_as_of_includes_later_retracted_value(env):
    """At turn 3 the setting was live even if retracted at turn 5."""
    _, mem, retriever = env
    mem.write("user", "plan", "pro", turn_id=1,
              summary_text=make_summary_text("user", "plan", "pro 会员"))
    mem.retract("user", "plan", turn_id=5)
    before = retriever.retrieve_as_of(3, "plan 会员")
    after = retriever.retrieve_as_of(5, "plan 会员")
    assert [s.atom.value for s in before.results] == ["pro"]
    assert after.results == []  # window closed exactly at the retract turn


def test_as_of_snapshot_is_complete_world_state(env):
    _, _, retriever = env
    seed(env)
    snap = retriever.retrieve_as_of(10)
    keys = {(s.atom.entity, s.atom.slot) for s in snap.results}
    assert keys == {("user", "db"), ("user", "editor"), ("svc", "refund")}


# --------------------------------------------------------------------- #
# poisoning property: current retrieval NEVER leaks non-active atoms
# --------------------------------------------------------------------- #
def test_zero_poisoning_property_under_evolution(env):
    store, mem, retriever = env
    mem.write("u", "s", "v1", turn_id=1, summary_text=make_summary_text("u", "s", "v1"))
    for t in range(2, 12):
        mem.write("u", "s", f"v{t}", turn_id=t,
                  summary_text=make_summary_text("u", "s", f"v{t} version"))
        mem.write("w", "x", f"o{t}", turn_id=t,
                  summary_text=make_summary_text("w", "x", f"o{t} other"))
    mem.retract("u", "s", turn_id=12)
    result = retriever.retrieve_current("s version v")
    assert all(s.atom.status == "active" for s in result.results)
    assert result.poisoning_ratio == 0.0
    assert store.verify_invariants() == []


# --------------------------------------------------------------------- #
# a notice follows the key, not the retired version
# --------------------------------------------------------------------- #
def test_rewritten_slot_raises_no_notice_after_retraction(env):
    _, mem, retriever = env
    mem.write("svc", "refund", {"window_days": 7}, turn_id=1)
    mem.retract("svc", "refund", turn_id=5)
    retired = retriever.retrieve_current("svc refund window_days")
    assert retired.results == []
    assert [n["type"] for n in retired.notices] == ["retracted"]

    mem.write("svc", "refund", {"window_days": 14}, turn_id=6)  # written again
    result = retriever.retrieve_current("svc refund window_days")
    assert [s.atom.value for s in result.results] == [{"window_days": 14}]
    assert result.notices == []


def test_rebound_slot_raises_no_notice_after_drift(env, tmp_path):
    store, _, retriever = env
    workspace = tmp_path / "repo"
    workspace.mkdir()
    payment = workspace / "payment.py"
    payment.write_text("def run():\n    return 1\n")
    watcher = AnchorWatcher(store)
    drifted = watcher.bind("proj", "payhook", {"entry": "run"}, 2, "payment.py",
                           workspace)
    payment.write_text("def run():\n    return 2\n")
    watcher.verify_anchors(workspace)
    assert drifted.atom_id in [n["atom_id"] for n in retriever.retrieve_current("payhook").notices]

    watcher.bind("proj", "payhook", {"entry": "run"}, 3, "payment.py", workspace)
    result = retriever.retrieve_current("payhook")
    assert [s.atom.status for s in result.results] == ["active"]
    assert result.notices == []
    assert store.verify_invariants() == []


# --------------------------------------------------------------------- #
# index maintenance entry points (the store itself needs none of them)
# --------------------------------------------------------------------- #
def test_writes_are_searchable_without_any_indexing_call(env):
    _, mem, retriever = env
    mem.write("user", "db", "PostgreSQL", turn_id=1)  # no retrieval text given
    assert retriever.retrieve_current("PostgreSQL 数据库").top.atom.value == "PostgreSQL"


def test_index_atom_repairs_a_missing_entry_and_never_replaces_text(env):
    store, mem, retriever = env
    atom = mem.write("user", "db", "PostgreSQL", turn_id=1).new_atom
    assert fts_ids(store, "postgresql") == [atom.atom_id]
    with store._transaction() as conn:  # a writer bypassing the store lost the entry
        conn.execute(
            "INSERT INTO memory_fts(memory_fts, rowid, summary_text)"
            " VALUES ('delete', ?, ?)", (atom.atom_id, atom.summary_text))
    assert fts_ids(store, "postgresql") == []
    retriever.index_atom(atom)
    assert fts_ids(store, "postgresql") == [atom.atom_id]

    # the indexed text is the store's, not that of the Atom object handed in
    with store._transaction() as conn:
        conn.execute("UPDATE memory_atoms SET summary_text = ? WHERE atom_id = ?",
                     (make_summary_text("user", "db", "sqlite"), atom.atom_id))
    retriever.index_atom(atom)
    assert fts_ids(store, "postgresql") == []
    assert fts_ids(store, "sqlite") == [atom.atom_id]


def test_index_all_rebuilds_from_the_store(env):
    _, _, retriever = env
    seed(env)
    assert retriever.index_all() == 3
    assert retriever.retrieve_current("退款规则").top.atom.slot == "refund"
    assert retriever.retrieve_as_of(4, "neovim").top.atom.slot == "editor"


# --------------------------------------------------------------------- #
# results as context, and the paths where retrieval has less to work with
# --------------------------------------------------------------------- #
def test_results_can_be_turned_into_context_items(env):
    """The agent context is a list of plain dictionaries, one per result."""
    seed(env)
    _, _, retriever = env
    result = retriever.retrieve_current("neovim")
    (item,) = result.context_items()
    assert item == result.top.as_context_item()
    assert (item["entity"], item["slot"], item["value"], item["status"]) == (
        "user", "editor", "neovim", "active")
    assert item["atom_id"] == result.top.atom.atom_id
    assert "fts" in item["match_reasons"] and isinstance(item["score"], float)
    assert retriever.retrieve_current("nothing like this at all").context_items() == []


def test_a_query_without_words_matches_nothing_and_breaks_nothing(env):
    seed(env)
    _, _, retriever = env
    for noise in ("!!!", "……", "   "):
        result = retriever.retrieve_current(noise)
        assert result.results == [] and result.notices == []
        assert result.top is None and result.poisoning_ratio == 0.0


def test_retrieval_still_ranks_by_tokens_when_the_full_text_index_fails(env, monkeypatch):
    """The index only ranks. When it cannot answer, every atom is still
    scored by its tokens: nothing is lost but the order."""
    seed(env)
    store, _, retriever = env

    class BrokenIndex:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, params=()):
            if "MATCH" in sql:
                raise sqlite3.OperationalError("database disk image is malformed")
            return self._conn.execute(sql, params)

    monkeypatch.setattr(store, "_conn", BrokenIndex(store._conn))
    found = retriever.retrieve_current("neovim")
    assert found.top.atom.slot == "editor"
    assert found.top.match_reasons == ("token_overlap",)
    back = retriever.retrieve_as_of(4, "neovim")
    assert back.top.atom.slot == "editor"
    assert back.top.match_reasons == ("token_overlap", "as_of")


def test_a_slot_unavailable_in_several_versions_raises_one_notice(env):
    """The notice is about the key, so it is raised once, for the most recent
    version that is not available."""
    _, mem, retriever = env
    old = mem.write("user", "db", "MySQL", turn_id=1).new_atom
    mem.retract("user", "db", turn_id=2)
    new = mem.write("user", "db", "PostgreSQL", turn_id=3).new_atom
    mem.retract("user", "db", turn_id=4)
    result = retriever.retrieve_current("mysql postgresql")
    assert result.results == []
    assert [(n["type"], n["atom_id"]) for n in result.notices] == [("retracted", new.atom_id)]
    assert result.notices[0]["atom_id"] != old.atom_id
    assert retriever.retrieve_by_key("user", "db") == (
        None, [{"type": "retracted", "entity": "user", "slot": "db",
                "atom_id": new.atom_id, "valid_from_turn": 3, "valid_to_turn": 4,
                "anchor_path": None}])


def test_retrieve_by_key_reports_the_retraction_and_skips_superseded_versions(env):
    _, mem, retriever = env
    mem.write("user", "db", "MySQL", turn_id=1)
    latest = mem.write("user", "db", "PostgreSQL", turn_id=2).new_atom
    mem.retract("user", "db", turn_id=3)
    active, notices = retriever.retrieve_by_key("user", "db")
    assert active is None
    assert [n["atom_id"] for n in notices] == [latest.atom_id]


def test_index_atom_ignores_an_atom_the_store_does_not_hold(env, monkeypatch):
    store, _, retriever = env
    seed(env)
    rebuilt = []
    real_rebuild = store.rebuild_fts_index

    def rebuild():
        rebuilt.append(1)
        return real_rebuild()

    monkeypatch.setattr(store, "rebuild_fts_index", rebuild)
    gone = dataclasses.replace(store.get_active("user", "db"), atom_id=4242)
    retriever.index_atom(gone)  # nothing to index: no error, and no rebuild
    assert rebuilt == []
    assert retriever.index_all() == 3
    assert rebuilt == [1]


def test_as_of_treats_a_query_without_words_as_a_listing(env):
    """Only words narrow a snapshot. A query that has none lists, as no
    query does."""
    seed(env)
    _, _, retriever = env
    listing = [s.atom.key for s in retriever.retrieve_as_of(4).results]
    assert len(listing) == 3
    for blank in ("", "   ", "……"):
        result = retriever.retrieve_as_of(4, blank)
        assert [s.atom.key for s in result.results] == listing
    narrow = retriever.retrieve_as_of(4, "   ", entity="user")
    assert {s.atom.entity for s in narrow.results} == {"user"}
