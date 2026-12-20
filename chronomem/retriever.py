"""Temporal-aware hybrid retriever and time-travel query (PRD v2.0, FR-R01 and FR-R02).

Two retrieval modes over the MVCC store:

``retrieve_current(query)``
    hybrid scoring = (entity, slot) exact-key match + FTS5 BM25 (Chinese
    bigram / stemmed-latin tokenization) + token-overlap score,
    with a **hard filter**: only ``status == 'active'`` atoms can be
    returned. Matching ``retracted`` / ``anchor_drifted`` atoms are surfaced
    as explicit *notices* so the agent can abstain instead of hallucinating.
    A notice is only raised for a key that has no active version: after a
    slot is retracted and later written again, it is answerable again.

``retrieve_as_of(turn_id, query)``
    reconstructs the exact world state at historical ``turn_id`` using the
    MVCC visibility windows ``valid_from_turn <= t AND (valid_to_turn IS NULL
    OR valid_to_turn > t)`` — answering "what config did we use before the
    change in turn N" style questions.

The full-text index (``memory_fts``) is owned and maintained by
:class:`~chronomem.store.MemoryStore` through triggers. It covers every
version, including expired, retracted and drifted ones, because time travel
and abstention notices have to recall those. The retriever only reads it;
:meth:`Retriever.index_atom` and :meth:`Retriever.index_all` remain for
compatibility and repair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chronomem.store import Atom, MemoryStore
from chronomem.tokenizer import (
    flatten_value,
    fts_query,
    make_summary_text,
    normalize_tokens,
)

__all__ = [
    "RetrievalResult",
    "Retriever",
    "ScoredAtom",
    "flatten_value",
    "make_summary_text",
]

# score fusion weights
W_FTS = 1.0        # FTS5 BM25 ranking position
W_KEY = 1.5        # exact (entity, slot) match
W_JACCARD = 0.6    # token overlap between query and summary


@dataclass(frozen=True)
class ScoredAtom:
    atom: Atom
    score: float
    match_reasons: tuple[str, ...] = ()

    def as_context_item(self) -> dict[str, Any]:
        """Dict view used to build the agent context / poisoning audit."""
        return {
            "atom_id": self.atom.atom_id,
            "namespace": self.atom.namespace,
            "entity": self.atom.entity,
            "slot": self.atom.slot,
            "value": self.atom.value,
            "status": self.atom.status,
            "valid_from_turn": self.atom.valid_from_turn,
            "anchor_path": self.atom.anchor_path,
            "score": round(self.score, 6),
            "match_reasons": list(self.match_reasons),
        }


@dataclass
class RetrievalResult:
    query: str
    results: list[ScoredAtom] = field(default_factory=list)
    notices: list[dict[str, Any]] = field(default_factory=list)

    @property
    def top(self) -> ScoredAtom | None:
        return self.results[0] if self.results else None

    @property
    def poisoning_ratio(self) -> float:
        """Share of returned context items that are NOT active — always 0.0
        by construction for the current-state retriever (hard filter)."""
        if not self.results:
            return 0.0
        stale = sum(1 for s in self.results if s.atom.status != "active")
        return stale / len(self.results)

    def context_items(self) -> list[dict[str, Any]]:
        return [s.as_context_item() for s in self.results]


class Retriever:
    """Hybrid (FTS5 + key match + token overlap) temporal-aware retriever."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ #
    # index maintenance
    # ------------------------------------------------------------------ #
    def index_atom(self, atom: Atom) -> None:
        """Make sure ``atom`` is searchable through the full-text index.

        The store keeps the index in sync through triggers, so writes do not
        need this call. It is kept for callers that wrote to the database
        behind the store's back. An external-content index cannot simply be
        asked whether a row is present (``SELECT ... FROM memory_fts`` reads
        the content table, not the index), so the entry is checked term by
        term, and the whole index is rebuilt when a term is missing: a
        partially lost entry cannot be patched without knowing what the
        index still holds.
        """
        missing = False
        with self.store._transaction() as conn:
            row = conn.execute(
                "SELECT summary_text FROM memory_atoms WHERE atom_id = ?", (atom.atom_id,)
            ).fetchone()
            if row is None:
                return
            for token in set((row["summary_text"] or "").split()):
                hit = conn.execute(
                    "SELECT 1 FROM memory_fts WHERE memory_fts MATCH ? AND rowid = ?",
                    (fts_query([token]), atom.atom_id),
                ).fetchone()
                if hit is None:
                    missing = True
                    break
        if missing:
            self.store.rebuild_fts_index()

    def index_all(self) -> int:
        """Rebuild the full-text index from the store; returns the atoms indexed."""
        return self.store.rebuild_fts_index()

    # ------------------------------------------------------------------ #
    # scoring helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _token_set(atom: Atom) -> set[str]:
        return set((atom.summary_text or "").split()) | {atom.entity, atom.slot}

    def _score(self, query_tokens: list[str], atom: Atom,
               fts_pos: int | None) -> tuple[float, tuple[str, ...]]:
        reasons: list[str] = []
        score = 0.0
        qset = set(query_tokens)
        overlap = self._token_set(atom) & qset
        if overlap:
            reasons.append("token_overlap")

        if fts_pos is not None:
            score += W_FTS * (1.0 / (1.0 + fts_pos))
            reasons.append("fts")

        if qset and overlap:
            score += W_JACCARD * (len(overlap) / len(qset))

        return score, tuple(reasons)

    def _key_bonus(self, query_tokens: list[str], atom: Atom) -> float:
        """Exact (entity, slot) match bonus: both identifiers appear in query."""
        q = set(query_tokens)
        hit = {atom.entity, atom.slot} <= q
        return W_KEY if hit else 0.0

    # ------------------------------------------------------------------ #
    # current-state retrieval
    # ------------------------------------------------------------------ #
    def retrieve_current(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int = 5,
        entity: str | None = None,
        slot: str | None = None,
    ) -> RetrievalResult:
        """Zero-poisoning current-state retrieval with abstention notices."""
        ns = namespace if namespace is not None else "default"
        query_tokens = normalize_tokens(query)

        fts_pos: dict[int, int] = {}
        if query_tokens:
            try:
                rows = self.store._conn.execute(
                    """
                    SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?
                    ORDER BY bm25(memory_fts) LIMIT 200
                    """,
                    (fts_query(query_tokens),),
                ).fetchall()
                fts_pos = {r[0]: i for i, r in enumerate(rows)}
            except Exception:
                fts_pos = {}

        candidates = {
            a.atom_id: a for a in self.store.all_atoms(namespace=ns)
            if a.atom_id in fts_pos or self._token_set(a) & set(query_tokens)
            or (entity and a.entity == entity and slot and a.slot == slot)
        }

        scored: list[ScoredAtom] = []
        # one notice per key, for its most recent unavailable version
        notices: dict[tuple[str, str, str], dict[str, Any]] = {}
        # whether a key seen among the non-active candidates is answerable now
        answerable: dict[tuple[str, str, str], bool] = {}
        # a caller that names a key is told about that key only
        named_key = (entity, slot) if entity is not None and slot is not None else None

        for atom_id, atom in candidates.items():
            score, reasons = self._score(query_tokens, atom, fts_pos.get(atom_id))
            key_bonus = self._key_bonus(query_tokens, atom)
            if key_bonus:
                reasons += ("key_match",)
                score += key_bonus
            if entity is not None and atom.entity == entity:
                score += 0.8
                reasons += ("entity_match",)
            if slot is not None and atom.slot == slot:
                score += 0.8
                reasons += ("slot_match",)
            # every candidate matched something, so its score is above zero
            sa = ScoredAtom(atom, score, reasons)
            if atom.status == "active":
                scored.append(sa)
            elif atom.status in ("retracted", "anchor_drifted"):
                if named_key is not None and (atom.entity, atom.slot) != named_key:
                    continue
                if atom.key not in answerable:
                    live = self.store.get_active(
                        atom.entity, atom.slot, namespace=atom.namespace
                    )
                    answerable[atom.key] = live is not None
                # never returned as a result; surfaced as an abstention notice,
                # but only while nothing active holds this key
                if not answerable[atom.key]:
                    notice = {
                        "type": atom.status,
                        "entity": atom.entity,
                        "slot": atom.slot,
                        "atom_id": atom.atom_id,
                        "valid_from_turn": atom.valid_from_turn,
                        "valid_to_turn": atom.valid_to_turn,
                        "anchor_path": atom.anchor_path,
                        "score": round(score, 6),
                    }
                    earlier = notices.get(atom.key)
                    if earlier is None or earlier["atom_id"] < atom.atom_id:
                        notices[atom.key] = notice

        scored.sort(key=lambda s: s.score, reverse=True)
        raised = sorted(notices.values(), key=lambda n: n["score"], reverse=True)
        return RetrievalResult(query, scored[:top_k], raised[:top_k])

    # ------------------------------------------------------------------ #
    # time travel
    # ------------------------------------------------------------------ #
    def retrieve_as_of(
        self,
        turn_id: int,
        query: str | None = None,
        *,
        namespace: str | None = None,
        top_k: int | None = None,
        entity: str | None = None,
        slot: str | None = None,
    ) -> RetrievalResult:
        """Exact world-state snapshot at historical ``turn_id``."""
        ns = namespace if namespace is not None else "default"
        snapshot = [
            a for a in self.store.snapshot_as_of(turn_id, namespace=ns)
            if a.key[0] == ns
        ]
        query_tokens = normalize_tokens(query) if query else []
        if query is None or not query_tokens:
            # no words to rank by, so this is a listing; entity and slot narrow it
            if entity is not None:
                snapshot = [a for a in snapshot if a.entity == entity]
            if slot is not None:
                snapshot = [a for a in snapshot if a.slot == slot]
            ordered = sorted(
                snapshot, key=lambda a: (a.entity, a.slot, -a.valid_from_turn)
            )
            results = [ScoredAtom(a, 1.0, ("snapshot",)) for a in ordered]
            label = (query or "").strip()
            return RetrievalResult(label or f"as_of:{turn_id}",
                                   results[: top_k or len(results)], [])

        fts_pos: dict[int, int] = {}
        try:
            rows = self.store._conn.execute(
                "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ? "
                "ORDER BY bm25(memory_fts) LIMIT 500",
                (fts_query(query_tokens),),
            ).fetchall()
            fts_pos = {r[0]: i for i, r in enumerate(rows)}
        except Exception:
            fts_pos = {}

        scored: list[ScoredAtom] = []
        for atom in snapshot:
            score, reasons = self._score(query_tokens, atom, fts_pos.get(atom.atom_id))
            key_bonus = self._key_bonus(query_tokens, atom)
            if key_bonus:
                reasons += ("key_match",)
                score += key_bonus
            if entity is not None and atom.entity == entity:
                score += 0.8
                reasons += ("entity_match",)
            if slot is not None and atom.slot == slot:
                score += 0.8
                reasons += ("slot_match",)
            if score > 0.0:
                scored.append(ScoredAtom(atom, score, (*reasons, "as_of")))
        scored.sort(key=lambda s: s.score, reverse=True)
        return RetrievalResult(query, scored[: top_k or len(scored)], [])

    # ------------------------------------------------------------------ #
    # convenience
    # ------------------------------------------------------------------ #
    def retrieve_by_key(
        self, entity: str, slot: str, *, namespace: str = "default"
    ) -> tuple[Atom | None, list[dict[str, Any]]]:
        """Direct ``(entity, slot)`` lookup: the active atom, and one notice
        when there is none. The notice names the most recent version that is
        not available; earlier ones are history."""
        active = self.store.get_active(entity, slot, namespace=namespace)
        notice: dict[str, Any] | None = None
        if active is None:
            for atom in self.store.versions(entity, slot, namespace=namespace):
                if (atom.status in ("retracted", "anchor_drifted")
                        and atom.valid_to_turn is not None):
                    notice = {
                        "type": atom.status,
                        "entity": entity,
                        "slot": slot,
                        "atom_id": atom.atom_id,
                        "valid_from_turn": atom.valid_from_turn,
                        "valid_to_turn": atom.valid_to_turn,
                        "anchor_path": atom.anchor_path,
                    }
        return active, [notice] if notice else []
