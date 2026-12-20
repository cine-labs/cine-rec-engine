"""Where a layer keeps its tables (RFC §7): the migrations that make
them, the one table that records which ran, and what startup does about
the ones that did not.

A layer declares `migrations()` — `Migration(id, sql)`, run in the
lexicographic order of their ids — and, for the tables it wants the
engine to know about, `tables()` (see `tables.register_layer_tables`).
This module applies the migrations and keeps their record in
`cine_rec_layer_migrations`, one tracker for every layer.

- `migrate` applies what has not run, each in one transaction, and
  refuses the whole layer when a migration that ran no longer has the
  checksum it ran with: its SQL changed afterwards, and what it made may
  not be what the layer's code now expects.
- `startup` is what `initialize` asks of each loaded layer: `None`, or
  the sentence that says why it cannot serve. It applies the migrations
  itself only when `CINE_REC_LAYERS_AUTO_MIGRATE=1`.
- `drop` removes a layer's declared tables and its record. Nothing else:
  what a layer kept without declaring it is not the engine's to remove.

`cine-rec layers migrate` and `cine-rec layers drop` are the two ways in;
on the request path a layer's table is read-only like everything else
it touches (`layers.runtime.ReadOnlyPool`).
"""

from __future__ import annotations

import hashlib
import inspect
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import asyncpg

from .. import tables as _tables

__all__ = [
    "ENV_AUTO_MIGRATE",
    "TRACKER_TABLE",
    "MigrationChanged",
    "applied",
    "auto_migrate",
    "checksum",
    "drop",
    "migrate",
    "register_tables_of",
    "startup",
    "steps_of",
    "unapplied_and_changed",
]

#: One tracker for every layer: (layer, migration_id, checksum, applied_at).
TRACKER_TABLE = "cine_rec_layer_migrations"
#: `=1`: `initialize` applies pending migrations instead of refusing the layer.
ENV_AUTO_MIGRATE = "CINE_REC_LAYERS_AUTO_MIGRATE"

_TRACKER_SQL = f"""
    CREATE TABLE IF NOT EXISTS {TRACKER_TABLE} (
        layer        text        NOT NULL,
        migration_id text        NOT NULL,
        checksum     text        NOT NULL,
        applied_at   timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (layer, migration_id)
    )
"""
# One advisory lock for every layer's run, so two processes bringing up
# one deployment cannot apply the same step at the same time. Session
# scoped: taken and given back on the connection that does the work.
_LOCK = "SELECT pg_advisory_lock(hashtext('cine_rec_layer_migrations'))"
_UNLOCK = "SELECT pg_advisory_unlock(hashtext('cine_rec_layer_migrations'))"


class MigrationChanged(Exception):
    """A migration that already ran no longer has the checksum it ran
    with. Nothing was applied."""


def auto_migrate() -> bool:
    raw = os.environ.get(ENV_AUTO_MIGRATE, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def checksum(migration: Any) -> str:
    """What identifies a migration's content: the SHA-256 of its SQL, or
    of a callable's source. The record in the tracker holds it, and a
    mismatch later is `MigrationChanged`."""
    sql = getattr(migration, "sql", None)
    if callable(sql):
        text = _source_of(sql)
    else:
        text = str(sql)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_of(fn: Any) -> str:
    try:
        return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', fn)}\n" \
            f"{inspect.getsource(fn)}"
    except (OSError, TypeError):  # built in, or defined at the prompt
        return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', fn)}"


def register_tables_of(layer: Any) -> Tuple[str, ...]:
    """The layer's own tables in the table map, by the names it gives them
    — so that its migrations, its `setup` and its SQL can all reach them
    as `{t_<layer>__<table>}`. `()` for a layer without `tables()`: it has
    none the engine knows about. Raises `TableMapError` for a name the
    map cannot hold."""
    hook = getattr(layer, "tables", None)
    names = () if hook is None else tuple(hook() or ())
    if names:
        _tables.register_layer_tables(str(layer.name), [str(n) for n in names])
    return tuple(str(n) for n in names)


def steps_of(layer: Any) -> Tuple[Any, ...]:
    """A layer's migrations in the order they run: by id, as strings sort."""
    hook = getattr(layer, "migrations", None)
    items = () if hook is None else tuple(hook() or ())
    return tuple(sorted(items, key=lambda m: str(getattr(m, "id", ""))))


def unapplied_and_changed(
    steps: Sequence[Any], done: Dict[str, str],
) -> Tuple[List[str], List[str]]:
    """Of `steps`, against the tracker's `done` (id -> checksum): the ids
    that have not run, in order, and the ids that ran with another
    checksum."""
    changed = [str(m.id) for m in steps if str(m.id) in done and done[str(m.id)] != checksum(m)]
    pending = [str(m.id) for m in steps if str(m.id) not in done]
    return pending, changed


async def applied(pool: Any, layer: str) -> Dict[str, str]:
    """What the tracker holds for a layer: migration id -> checksum. `{}`
    when there is no tracker yet, or the layer never migrated."""
    async with pool.acquire() as conn:
        return await _read(conn, layer)


async def _read(conn: Any, layer: str) -> Dict[str, str]:
    try:
        rows = await conn.fetch(
            f"SELECT migration_id, checksum FROM {TRACKER_TABLE} WHERE layer = $1", layer)
    except asyncpg.UndefinedTableError:
        return {}
    return {r["migration_id"]: r["checksum"] for r in rows}


def _refuse_changed(layer: str, steps: Sequence[Any], done: Dict[str, str]) -> None:
    _, changed = unapplied_and_changed(steps, done)
    if changed:
        raise MigrationChanged(
            f"{layer}: migration {changed[0]!r} changed after it ran — its checksum no"
            " longer matches the record. Put back the SQL that ran and add a new"
            " migration for the change; or, in a database that may be rebuilt, drop"
            f" the layer's tables (`cine-rec layers drop --layer {layer}`) and migrate"
            " again")


async def _run(conn: Any, migration: Any) -> None:
    """One migration on one connection, inside the caller's transaction.
    A string runs as a statement batch with no arguments; a callable gets
    the connection."""
    sql = getattr(migration, "sql", None)
    if callable(sql):
        result = sql(conn)
        if inspect.isawaitable(result):
            await result
    else:
        await conn.execute(_tables.resolve(str(sql)))


async def migrate(pool: Any, layer: Any) -> List[str]:
    """Apply a layer's migrations that have not run, each in its own
    transaction, and record each as it commits. Returns the ids applied.

    Raises `MigrationChanged` — and applies nothing — when a migration
    that ran no longer matches its record, and whatever a migration
    raises, after that one's transaction rolled back. The ones before it
    stayed applied: each is its own transaction."""
    steps = steps_of(layer)
    if not steps:
        return []
    name = str(layer.name)
    register_tables_of(layer)  # a migration may create one of them by placeholder
    async with pool.acquire() as conn:
        await conn.execute(_LOCK)
        try:
            await conn.execute(_TRACKER_SQL)
            done = await _read(conn, name)
            _refuse_changed(name, steps, done)
            ran: List[str] = []
            for migration in steps:
                mid = str(migration.id)
                if mid in done:
                    continue
                async with conn.transaction():
                    await _run(conn, migration)
                    await conn.execute(
                        f"INSERT INTO {TRACKER_TABLE} (layer, migration_id, checksum)"
                        " VALUES ($1, $2, $3)", name, mid, checksum(migration))
                ran.append(mid)
            return ran
        finally:
            await conn.execute(_UNLOCK)


async def startup(pool: Any, layer: Any) -> Optional[str]:
    """What stops a loaded layer from serving, as far as its migrations
    go — `None` when nothing does.

    At startup the engine only checks: a migration that has not run, or
    one that ran and changed since, is a layer that cannot serve from
    tables that are not there (or not what its code expects). With
    `CINE_REC_LAYERS_AUTO_MIGRATE=1` it applies them instead, as
    `cine-rec layers migrate` would. Never raises: what goes wrong is
    the answer."""
    steps = steps_of(layer)
    if not steps:
        return None
    name = str(layer.name)
    if auto_migrate():
        try:
            await migrate(pool, layer)
        except MigrationChanged as e:
            return str(e)
        except Exception as e:  # noqa: BLE001 — a failed migration is the answer
            return f"migration failed: {e!r}"
        return None
    try:
        done = await applied(pool, name)
    except Exception as e:  # noqa: BLE001 — the tracker could not be read
        return f"its migrations could not be read: {e!r}"
    pending, changed = unapplied_and_changed(steps, done)
    if changed:
        return (
            f"migration {changed[0]!r} changed after it ran — its checksum no longer"
            " matches the record. Put back the SQL that ran and add a new migration"
            " for the change; or, in a database that may be rebuilt, drop the layer's"
            f" tables (`cine-rec layers drop --layer {name}`) and migrate again")
    if pending:
        return (
            f"{len(pending)} migration(s) not applied: {', '.join(pending)} — run"
            f" `cine-rec layers migrate`, or set {ENV_AUTO_MIGRATE}=1")
    return None


async def drop(pool: Any, layer: str, tables_of_layer: Sequence[str]) -> List[str]:
    """Drop a layer's declared tables and its record in the tracker.
    Returns what was dropped, by its physical names.

    The layer's default schema goes only when nothing is left in it:
    whatever else a layer kept there, undeclared, is not the engine's to
    remove. A table the schema map sent elsewhere is dropped where it is.
    """
    dropped: List[str] = []
    async with pool.acquire() as conn:
        await conn.execute(_LOCK)
        try:
            for table in tables_of_layer:
                physical = _tables.layer_table_name(layer, table)
                await conn.execute(f"DROP TABLE IF EXISTS {physical} CASCADE")
                dropped.append(physical)
            if await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", TRACKER_TABLE):
                await conn.execute(f"DELETE FROM {TRACKER_TABLE} WHERE layer = $1", layer)
            schema = f"ext_{layer}"
            left = await conn.fetchval(
                "SELECT count(*) FROM pg_class c JOIN pg_namespace n"
                " ON n.oid = c.relnamespace WHERE n.nspname = $1", schema)
            if not left:
                await conn.execute(f"DROP SCHEMA IF EXISTS {schema}")
        finally:
            await conn.execute(_UNLOCK)
    return dropped
