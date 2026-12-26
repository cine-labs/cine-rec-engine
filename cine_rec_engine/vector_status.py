"""Which vector inputs are off, and why.

Embeddings are optional: without pgvector, or without an embedding column,
the KNN channel and the overview cosine are off and the engine answers from
the rest. That is a state of the installation, not a failure of a request —
it is warned about once and shown in /health and /metrics, and it does not
mark an answer degraded. An error that may pass (a lost connection, a
timeout) is the other kind: it is raised, and the caller degrades that one
answer.
"""

from __future__ import annotations

from typing import Any, Dict

from loguru import logger

PGVECTOR = "pgvector"

_OFF: Dict[str, str] = {}  # embedding column, or PGVECTOR -> why


def switch_off(what: str, why: Any) -> None:
    """Record that a column (or pgvector itself) is missing; the first
    time is a warning."""
    if what not in _OFF:
        logger.warning(f"vector search is off for {what}: {why}")
    _OFF[what] = str(why)


def off() -> Dict[str, str]:
    """What is off now: {embedding column, or "pgvector": why}."""
    return dict(_OFF)


def reset() -> None:
    """Test hook — the record is process-global."""
    _OFF.clear()


async def attach_codec(conn: Any) -> bool:
    """Register the vector codec on this connection. False when pgvector
    is not installed, as a package or as an extension; any other error is
    raised."""
    try:
        from pgvector.asyncpg import register_vector
    except ImportError as e:
        switch_off(PGVECTOR, f"the Python package is missing ({e})")
        return False
    try:
        await register_vector(conn)
    except ValueError as e:  # asyncpg: "unknown type: public.vector"
        switch_off(PGVECTOR, e)
        return False
    _OFF.pop(PGVECTOR, None)  # installed since
    return True
