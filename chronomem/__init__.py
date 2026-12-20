"""ChronoMem: a long-term memory engine for AI agents.

Memory is stored as versioned atoms with explicit validity windows, so an
agent can always tell what is currently true, what used to be true, and which
memory it should not trust. Start with :class:`chronomem.store.MemoryStore`,
:class:`chronomem.resolver.ConflictResolver` and
:class:`chronomem.retriever.Retriever`.
"""

import sys

# ruff takes requires-python for an answer, but pip only checks it on install:
# a source checkout run with an older interpreter would otherwise fail deep
# inside a submodule with "module 'enum' has no attribute 'StrEnum'".
if sys.version_info < (3, 11):  # noqa: UP036  # pragma: no cover - the tests need 3.11
    raise ImportError(
        "ChronoMem needs Python 3.11 or newer; this interpreter is "
        f"Python {'.'.join(str(part) for part in sys.version_info[:3])}."
    )

__version__ = "0.2.0"
