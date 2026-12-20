"""Fixtures shared by the whole test suite."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from typing import Any

import pytest


def _is_open(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return False
    return True


@pytest.fixture(autouse=True)
def _no_leaked_connections() -> Iterator[list[sqlite3.Connection]]:
    """Every SQLite connection opened during a test must be closed by its end.

    A leaked connection keeps the write-ahead log sidecar files alive and, on
    newer Pythons, raises a ResourceWarning when it is collected. Imports run
    before this fixture is active, so a cache opened at import time (tiktoken
    keeps one) is not counted.
    """
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    sqlite3.connect = tracking_connect  # type: ignore[assignment]
    try:
        yield opened
    finally:
        sqlite3.connect = real_connect  # type: ignore[assignment]
        leaked = [conn for conn in opened if _is_open(conn)]
        for conn in leaked:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
    assert not leaked, f"{len(leaked)} SQLite connection(s) left open by the test"
