"""A layer's tables against a real pgvector: the migrations that make
them and their record, what startup says about them, the tables on the
request path, and `cine-rec layers migrate` / `drop` end to end.
"""

from __future__ import annotations

import asyncio

import asyncpg
import pytest

from cine_rec_engine import cli, init_db, tables
from cine_rec_engine.layers import LayerBase, LayerError, Migration, registry, storage
from cine_rec_engine.layers.runtime import ReadOnlyPool
from cine_rec_engine.service import RecommendationService

pytestmark = pytest.mark.integration

INIT = Migration("0001_init", """
    CREATE SCHEMA IF NOT EXISTS ext_mood;
    CREATE TABLE IF NOT EXISTS {t_mood__vectors} (id bigint PRIMARY KEY, v vector(3));
    CREATE TABLE IF NOT EXISTS {t_mood__tags} (id bigint, tag text);
""")
INDEX = Migration("0002_tags_index",
                  "CREATE INDEX IF NOT EXISTS mood_tags_tag ON {t_mood__tags} (tag)")


class TablesLayer(LayerBase):
    """A layer whose migrations make two tables, both declared."""

    name = "mood"
    version = "1.0.0"

    def __init__(self, *migrations: Migration, names=("vectors", "tags")) -> None:
        self._migrations = migrations
        self._names = names

    def migrations(self):
        return list(self._migrations)

    def tables(self):
        return list(self._names)


@pytest.fixture()
async def clean_layer(integration_env, monkeypatch):
    """The layer's schema and record are gone before and after each test."""
    pool = integration_env["pool"]
    for var in (registry.ENV_LAYERS, registry.ENV_STRICT, registry.ENV_PATHS,
                "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    tables.reset()
    await _wipe(pool)
    try:
        yield pool
    finally:
        registry.reset_registered()
        tables.reset()
        await _wipe(pool)


async def _wipe(pool) -> None:
    await pool.execute("DROP SCHEMA IF EXISTS ext_mood CASCADE")
    if await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", storage.TRACKER_TABLE):
        await pool.execute(f"DELETE FROM {storage.TRACKER_TABLE} WHERE layer = 'mood'")
    await pool.execute("DROP TABLE IF EXISTS public.mood_vectors CASCADE")


async def exists(pool, name: str) -> bool:
    return bool(await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", name))


async def schema_exists(pool, name: str) -> bool:
    return bool(await pool.fetchval("SELECT count(*) FROM pg_namespace WHERE nspname = $1", name))


async def run_cli(*argv: str) -> int:
    """`cine-rec` as a process would run it: `main` starts its own loop."""
    return await asyncio.to_thread(cli.main, list(argv))


# --- the migrations and their record --------------------------------------------------


async def test_migrate_makes_the_tables_where_the_layer_said_and_records_each(clean_layer):
    pool = clean_layer
    layer = TablesLayer(INIT, INDEX)

    assert await storage.migrate(pool, layer) == ["0001_init", "0002_tags_index"]

    assert await exists(pool, "ext_mood.vectors") and await exists(pool, "ext_mood.tags")
    assert await exists(pool, "ext_mood.mood_tags_tag")
    assert await storage.applied(pool, "mood") == {
        "0001_init": storage.checksum(INIT), "0002_tags_index": storage.checksum(INDEX)}
    assert await storage.migrate(pool, layer) == []            # again: nothing to do
    assert await storage.startup(pool, layer) is None


async def test_a_migration_added_later_runs_alone(clean_layer):
    pool = clean_layer
    await storage.migrate(pool, TablesLayer(INIT))

    assert await storage.migrate(pool, TablesLayer(INIT, INDEX)) == ["0002_tags_index"]
    assert sorted(await storage.applied(pool, "mood")) == ["0001_init", "0002_tags_index"]


async def test_a_migration_that_changed_after_it_ran_is_refused(clean_layer):
    pool = clean_layer
    await storage.migrate(pool, TablesLayer(INIT))
    await pool.execute(
        f"UPDATE {storage.TRACKER_TABLE} SET checksum = 'what it ran with'"
        " WHERE layer = 'mood' AND migration_id = '0001_init'")

    verdict = await storage.startup(pool, TablesLayer(INIT, INDEX))
    assert verdict.startswith("migration '0001_init' changed after it ran")
    with pytest.raises(storage.MigrationChanged):
        await storage.migrate(pool, TablesLayer(INIT, INDEX))
    assert not await exists(pool, "ext_mood.mood_tags_tag")  # nothing was applied
    assert await storage.applied(pool, "mood") == {"0001_init": "what it ran with"}


async def test_a_failing_migration_leaves_no_trace_of_itself(clean_layer):
    pool = clean_layer
    broken = Migration("0002_broken", "CREATE TABLE {t_mood__tags} (again bigint)")
    with pytest.raises(asyncpg.DuplicateTableError):
        await storage.migrate(pool, TablesLayer(INIT, broken))
    assert sorted(await storage.applied(pool, "mood")) == ["0001_init"]


# --- what startup does with it --------------------------------------------------------


async def test_a_layer_that_never_migrated_stops_startup(clean_layer, capsys):
    svc = RecommendationService(layers=[TablesLayer(INIT)])
    with pytest.raises(LayerError, match=r"migrations: 1 migration\(s\) not applied: 0001_init"):
        await svc.initialize(clean_layer)
    assert not await exists(clean_layer, "ext_mood.vectors")


async def test_with_the_switch_on_startup_applies_the_migrations(clean_layer, monkeypatch):
    monkeypatch.setenv(storage.ENV_AUTO_MIGRATE, "1")
    svc = RecommendationService(layers=[TablesLayer(INIT)])
    await svc.initialize(clean_layer)
    assert await exists(clean_layer, "ext_mood.vectors") and svc.layers.names == ("mood",)


async def test_a_layer_whose_migrations_ran_starts(clean_layer):
    await storage.migrate(clean_layer, TablesLayer(INIT))
    svc = RecommendationService(layers=[TablesLayer(INIT)])
    await svc.initialize(clean_layer)
    assert svc.layers.names == ("mood",)
    assert tables.layer_tables() == {"mood__tags": "ext_mood.tags",
                                     "mood__vectors": "ext_mood.vectors"}


# --- the map, the request path, drop --------------------------------------------------


async def test_the_map_sends_a_layer_table_elsewhere_and_startup_verifies_it(
        clean_layer, monkeypatch):
    pool = clean_layer
    monkeypatch.setenv("CINE_REC_TABLE_MOOD__VECTORS", "public.mood_vectors")
    assert tables.register_layer_tables("mood", ["vectors"]) == {
        "mood__vectors": "public.mood_vectors"}
    await storage.migrate(pool, TablesLayer(INIT))

    assert await exists(pool, "public.mood_vectors")
    assert not await exists(pool, "ext_mood.vectors")
    async with pool.acquire() as conn:
        assert await init_db.check_schema(conn) == []  # the mapped table is there

    await storage.drop(pool, "mood", ["vectors", "tags"])
    async with pool.acquire() as conn:  # a mapped table that is gone is a hard problem
        assert await init_db.check_schema(conn) == [
            "mapped table mood__vectors -> public.mood_vectors: not found in the database"]


async def test_on_the_request_path_a_layers_table_is_read_by_its_placeholder(clean_layer):
    pool = clean_layer
    await storage.migrate(pool, TablesLayer(INIT))
    tables.register_layer_tables("mood", ["vectors", "tags"])

    await pool.execute("INSERT INTO ext_mood.tags VALUES (1, 'heist'), (1, 'revenge')")
    rows = await ReadOnlyPool(pool, None, 2.0).fetch(
        "SELECT tag FROM {t_mood__tags} WHERE id = $1 ORDER BY tag", 1)

    assert rows == [{"tag": "heist"}, {"tag": "revenge"}]


async def test_drop_removes_the_tables_the_record_and_the_empty_schema(clean_layer):
    pool = clean_layer
    await storage.migrate(pool, TablesLayer(INIT, INDEX))

    assert await storage.drop(pool, "mood", ["vectors", "tags"]) == [
        "ext_mood.vectors", "ext_mood.tags"]

    assert not await exists(pool, "ext_mood.vectors") and not await schema_exists(pool, "ext_mood")
    assert await storage.applied(pool, "mood") == {}


async def test_drop_leaves_what_the_layer_kept_without_declaring(clean_layer):
    pool = clean_layer
    await storage.migrate(pool, TablesLayer(INIT))
    await pool.execute("CREATE TABLE ext_mood.kept_quietly (id bigint)")

    await storage.drop(pool, "mood", ["vectors", "tags"])

    assert await exists(pool, "ext_mood.kept_quietly") and await schema_exists(pool, "ext_mood")


# --- the commands ---------------------------------------------------------------------


@pytest.fixture()
def dsn(integration_dsn):
    return integration_dsn


async def test_the_commands_migrate_and_drop_end_to_end(clean_layer, dsn, monkeypatch, capsys):
    pool = clean_layer
    registry.register(TablesLayer(INIT))
    monkeypatch.setenv("DATABASE_URL", dsn)

    assert await run_cli("layers", "migrate") == 0
    assert "mood: applied 0001_init" in capsys.readouterr().out
    assert await exists(pool, "ext_mood.vectors")

    assert await run_cli("layers", "migrate") == 0
    assert "mood: up to date" in capsys.readouterr().out

    assert await run_cli("layers", "drop", "--layer", "mood") == 0
    assert "mood: dropped ext_mood.vectors, ext_mood.tags" in capsys.readouterr().out
    assert not await exists(pool, "ext_mood.vectors") and not await schema_exists(pool, "ext_mood")


async def test_the_migrate_command_refuses_a_changed_migration(
        clean_layer, dsn, monkeypatch, capsys):
    pool = clean_layer
    registry.register(TablesLayer(INIT))
    monkeypatch.setenv("DATABASE_URL", dsn)

    assert await run_cli("layers", "migrate") == 0
    capsys.readouterr()
    await pool.execute(
        f"UPDATE {storage.TRACKER_TABLE} SET checksum = 'x'"
        " WHERE layer = 'mood' AND migration_id = '0001_init'")
    assert await run_cli("layers", "migrate") == 1
    assert "changed after it ran" in capsys.readouterr().err
