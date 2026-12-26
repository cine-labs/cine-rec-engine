"""A title's identity across the engine: (tmdb_id, media_type).

TMDB ids collide across media — movie 155 is not tv 155 — so a pool, a
seed guard or a score map keyed by the bare id would merge two titles.
"""

from __future__ import annotations

from typing import Any, Iterable, Set, Tuple

#: A title's identity: TMDB ids collide across media (movie 155 is not
#: tv 155), so every candidate is keyed by (tmdb_id, media_type).
MediaKey = Tuple[int, str]

#: The media a bare seed id can stand for.
MEDIA_TYPES: Tuple[str, ...] = ("movie", "tv")


def media_key(row: dict) -> MediaKey:
    """A catalog or candidate row's (tmdb_id, media_type) — the pool's
    identity. A row without a media type is a movie, as everywhere else
    in the engine."""
    return (row["id"], row.get("media_type") or "movie")


def encode_key(key: MediaKey) -> str:
    """A title as a JSON object key: "<id>:<media_type>"."""
    return f"{key[0]}:{key[1]}"


def result_key(row: dict) -> MediaKey:
    """The same identity for a result row (`tmdb_id`, not `id`)."""
    return (row["tmdb_id"], row.get("media_type") or "movie")


def guard_keys(items: Iterable[Any]) -> Set[MediaKey]:
    """A set of guarded titles from ids and keys: `(id, media_type)` is
    that title, a bare id (or `(id, None)`) is the id in both media."""
    out: Set[MediaKey] = set()
    for item in items:
        if isinstance(item, tuple):
            sid, mt = item
        else:
            sid, mt = item, None
        if mt:
            out.add((sid, mt))
        else:
            out.update((sid, m) for m in MEDIA_TYPES)
    return out
