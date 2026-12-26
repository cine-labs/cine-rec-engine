"""The embedding spaces of layers (RFC §4): a vector column a request
selects by its full name, "<layer>.<key>".

A layer space is not registered in `REC_MODELS`, deliberately. Those
keys are selectable through `/set_model` and `vector_space=`, and the
user-vector path resolves them to columns on the catalog tables — a
space that lives in a layer table would break it. So the spaces sit in
the layer registry, and `find_similar` is what takes one.

Two kinds, by where the column lives:

- On the catalog (`tmdb_media`, `tmdb_movies`, `tmdb_tv`): the engine's
  own queries read it under its column, exactly as they read a
  registered model's. Nothing in `generate_knn_candidates` and
  `semantic_similarity_by_key` changes.
- On any other table, the layer's own included, keyed by
  `key_columns`: the two queries here read it. They return keys and
  similarities, and the rows come from the catalog
  (`queries.hydrate_candidates`) — a layer's table needs nothing but
  its key and its vectors. A seed is read from that table too, so a
  vector given in `seed_vectors` (the by-text seed) is not consulted.

At startup each space is checked against the database. One whose table
or column is missing, or whose column is not a `vector` of the declared
dimension, is switched off with a warning — an embedding is an optional
input, and the layer itself still loads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from loguru import logger

from .. import tables as _tables
from ..media_keys import MediaKey

__all__ = [
    "CATALOG_TABLES",
    "BoundSpace",
    "check",
    "check_all",
    "knn",
    "pair_similarity",
]

#: Logical tables whose columns the engine's own embedding queries read.
CATALOG_TABLES: FrozenSet[str] = frozenset({"tmdb_media", "tmdb_movies", "tmdb_tv"})
#: Where those queries in fact read. The cosine one unions both, so a
#: column on the catalog has to be on both.
_FACT_TABLES: Tuple[str, ...] = ("tmdb_movies", "tmdb_tv")

#: A column or key name as it may enter a statement unquoted.
_SQL_IDENT = re.compile(r"[a-z_][a-z0-9_]*")
_VECTOR_TYPE = re.compile(r"vector\((\d+)\)")

#: How many times `limit` the nearest-neighbor query reads before the
#: rating and vote floors cut: a layer's table has no votes to filter on.
_OVERFETCH = 3
_RATING_FLOOR = 5.5  # the engine's KNN channel floor

_COLUMN_SQL = """
    SELECT to_regclass($1) IS NOT NULL AS present,
           to_regoperator('<=>(vector, vector)') IS NOT NULL AS has_operator,
           (SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a
            WHERE a.attrelid = to_regclass($1) AND a.attname = $2
              AND a.attnum > 0 AND NOT a.attisdropped) AS typ
"""

_KNN_SQL = """
    WITH seed AS (
        SELECT {col} AS v FROM {table}
        WHERE {k0} = $1 AND {k1} = $2 AND {col} IS NOT NULL)
    SELECT c.{k0} AS id, c.{k1} AS media_type,
           GREATEST(0.0, 1 - (c.{col} <=> (SELECT v FROM seed))) AS knn_similarity
    FROM {table} c
    WHERE (SELECT v FROM seed) IS NOT NULL
      AND c.{col} IS NOT NULL{same_medium}
      AND NOT (c.{k0} = $1 AND c.{k1} = $2)
    ORDER BY c.{col} <=> (SELECT v FROM seed)
    LIMIT $3
"""

_PAIRS_SQL = """
    WITH s AS (
        SELECT {k0} AS id, {k1} AS media_type, {col} AS v FROM {table}
        WHERE ({k0}, {k1}) IN (SELECT * FROM unnest($1::bigint[], $2::text[]))
    ), c AS (
        SELECT {k0} AS id, {k1} AS media_type, {col} AS v FROM {table}
        WHERE ({k0}, {k1}) IN (SELECT * FROM unnest($3::bigint[], $4::text[]))
    )
    SELECT s.id AS seed_id, s.media_type AS seed_type,
           c.id AS cand_id, c.media_type AS cand_type,
           GREATEST(0.0, 1 - (s.v <=> c.v)) AS sim
    FROM s CROSS JOIN c
    WHERE s.v IS NOT NULL AND c.v IS NOT NULL
"""


@dataclass(frozen=True)
class BoundSpace:
    """An `EmbeddingSpace` as the engine holds it: what was declared, and
    what the database said about it at startup (`check`)."""

    bound: Any
    space: Any
    name: str                      # "<layer>.<key>"
    column: str
    key_columns: Tuple[str, str]
    on_catalog: bool
    table: Optional[str]           # the physical name; None on the catalog
    dim: Optional[int] = None      # what the column holds
    problem: Optional[str] = None  # why it is switched off, when it is

    @property
    def available(self) -> bool:
        return self.problem is None


    @classmethod
    def bind(cls, bound: Any, space: Any) -> "BoundSpace":
        """One declared space, with its table resolved. Nothing here
        touches the database; a name that cannot be resolved switches the
        space off."""
        layer = str(bound.name)
        key = str(getattr(space, "key", ""))
        column = str(getattr(space, "column", ""))
        keys: Tuple[Any, ...] = tuple(getattr(space, "key_columns", ()) or ())
        logical = str(getattr(space, "table", "tmdb_media") or "tmdb_media")
        made = cls(bound=bound, space=space, name=f"{layer}.{key}", column=column,
                   key_columns=("id", "media_type"), on_catalog=logical in CATALOG_TABLES,
                   table=None)

        def off(problem: str) -> "BoundSpace":
            return replace(made, problem=problem)

        if not _SQL_IDENT.fullmatch(column):
            return off(f"column {column!r} is not a lower-case identifier")
        if len(keys) != 2 or not all(isinstance(k, str) and _SQL_IDENT.fullmatch(k)
                                     for k in keys):
            return off(f"key_columns {keys!r} must be two lower-case column names")
        made = replace(made, key_columns=(keys[0], keys[1]))
        if made.on_catalog:
            return made
        # A layer names its own table by its local name; its registered
        # one carries the layer's prefix.
        for candidate in (logical, f"{layer}__{logical}"):
            try:
                return replace(made, table=_tables.name(candidate))
            except _tables.TableMapError:
                continue
        return off(f"table {logical!r} is not a registered table")


# --- at startup ---------------------------------------------------------------


async def check(space: BoundSpace, pool: Any) -> BoundSpace:
    """What the database says about a space: read once, at startup.

    The column has to be a `vector`, of one dimension wherever it is
    read, and of the declared one when the space declares it. Anything
    else switches the space off (`problem` set) — it never fails the
    layer."""
    if space.problem is not None:
        return space
    where = ([(t, _tables.name(t)) for t in _FACT_TABLES] if space.on_catalog
             else [("", space.table or "")])
    dims: List[int] = []
    for logical, physical in where:
        where_it_is = f"on {logical}" if logical else f"on {physical}"
        try:
            rows = await _read(pool, _COLUMN_SQL, physical, space.column)
        except Exception as e:  # noqa: BLE001 — a check that cannot run says so
            return replace(space, problem=f"{space.column} cannot be read {where_it_is}: {e!r}")
        row = rows[0] if rows else None
        if row is None or not row["present"]:
            return replace(space, problem=f"table {physical} does not exist")
        if not row["has_operator"]:
            return replace(
                space, problem="pgvector is not installed: the database has no <=> for vector")
        match = _VECTOR_TYPE.fullmatch(str(row["typ"] or ""))
        if not match:
            return replace(space, problem=(
                f"{space.column} is {row['typ'] or 'missing'} {where_it_is}, not a vector column"))
        dims.append(int(match.group(1)))
    if len(set(dims)) > 1:
        return replace(space, problem=(
            f"{space.column} holds {dims[0]}-dimensional vectors on {_FACT_TABLES[0]}"
            f" and {dims[1]} on {_FACT_TABLES[1]}"))
    declared = getattr(space.space, "dim", None)
    if declared is not None and declared != dims[0]:
        return replace(space, problem=(
            f"{space.column} holds {dims[0]}-dimensional vectors; the space declares {declared}"))
    return replace(space, dim=dims[0])


async def check_all(spaces: Sequence[BoundSpace], pool: Any) -> Tuple[BoundSpace, ...]:
    """`check` over every space of a registry, each one a warning when it
    is switched off."""
    checked = []
    for space in spaces:
        try:
            after = await check(space, pool)
        except Exception as e:  # noqa: BLE001 — never a reason not to start
            after = replace(space, problem=f"could not be checked: {e!r}")
        if not after.available:
            logger.warning(f"layers: space {space.name} is off: {after.problem}")
        checked.append(after)
    return tuple(checked)


# --- the request path: a space on the layer's own table ------------------------


def _sql(template: str, space: BoundSpace, **extra: str) -> str:
    """Fill a statement's names. Every one of them is a validated
    identifier or a name the table map resolved — nothing a layer wrote
    reaches a statement unchecked."""
    k0, k1 = space.key_columns
    return template.format(k0=k0, k1=k1, col=space.column, table=space.table, **extra)


async def _read(pool: Any, sql: str, *args: Any) -> List[Any]:
    from .. import db as _db

    async with pool.acquire() as conn:
        return await _db.fetch(conn, sql, *args)


async def knn(
    pool: Any,
    space: BoundSpace,
    seed_id: int,
    seed_media: str,
    limit: int,
    allow_cross_media: bool = False,
    vote_floor: Optional[int] = None,
) -> List[dict]:
    """The titles nearest to one seed in a space on the layer's own
    table — the rows the engine's KNN channel returns (`via="knn"`, with
    `knn_similarity`), after the same rating and vote floors.

    The seed's own row is left out in its own medium only: movie 155
    stays a candidate for tv seed 155, as in the engine's channel."""
    from .. import queries as _queries

    sql = _sql(_KNN_SQL, space, same_medium=(
        "" if allow_cross_media else f" AND c.{space.key_columns[1]} = $2"))
    found = await _read(pool, sql, seed_id, seed_media, limit * _OVERFETCH)
    if not found:
        return []
    similarity = {(int(r["id"]), str(r["media_type"])): float(r["knn_similarity"])
                  for r in found}
    rank = {key: i for i, key in enumerate(similarity)}  # the query's own order
    rows = await _queries.hydrate_candidates(pool, list(similarity))
    out: List[dict] = []
    for row in rows:
        key = (row["id"], row.get("media_type") or "movie")
        sim = similarity.get(key)
        if sim is None or (row.get("vote_average") or 0) < _RATING_FLOOR:
            continue
        need = vote_floor if vote_floor is not None else _queries._vote_floor(
            row.get("media_type"))
        if (row.get("vote_count") or 0) < need:
            continue
        full = dict(row)
        full["via"] = "knn"
        full["knn_similarity"] = sim
        out.append(full)
    out.sort(key=lambda row: rank[(row["id"], row.get("media_type") or "movie")])
    return out[:limit]


async def pair_similarity(
    pool: Any,
    space: BoundSpace,
    seeds: Sequence[Tuple[int, str]],
    cands: Sequence[Tuple[int, str]],
) -> Dict[MediaKey, Dict[MediaKey, float]]:
    """The cosine of every (seed, candidate) pair in a space on the
    layer's own table: `{seed: {candidate: similarity}}`, every title by
    its (tmdb_id, media_type) and a seed with no vector omitted — the
    shape `semantic_similarity_by_key` returns."""
    if not seeds or not cands:
        return {}
    rows = await _read(
        pool, _sql(_PAIRS_SQL, space),
        [int(k[0]) for k in seeds], [str(k[1]) for k in seeds],
        [int(k[0]) for k in cands], [str(k[1]) for k in cands])
    out: Dict[MediaKey, Dict[MediaKey, float]] = {}
    for r in rows:
        out.setdefault((int(r["seed_id"]), str(r["seed_type"])), {})[
            (int(r["cand_id"]), str(r["cand_type"]))] = float(r["sim"])
    return out
