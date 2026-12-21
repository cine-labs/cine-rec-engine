"""A layer's build jobs against a real pgvector: the table that remembers
every run, the watermark one run hands the next, what a failure ends,
two builds not overlapping, and `cine-rec layers build` end to end.
"""

from __future__ import annotations

import asyncio

import pytest

from cine_rec_engine import cli, db
from cine_rec_engine.layers import Job, LayerBase, Migration, jobs, registry, storage

pytestmark = pytest.mark.integration

INIT = Migration("0001_runs", """
    CREATE SCHEMA IF NOT EXISTS ext_mood;
    CREATE TABLE IF NOT EXISTS {t_mood__runs} (
        id serial PRIMARY KEY, since timestamptz, built_at timestamptz DEFAULT now());
""")


async def collect(pool, since, config):
    """A job as a layer writes one: the real pool, its watermark, and its
    table by placeholder — a job is where a layer writes."""
    async with pool.acquire() as conn:
        await db.execute(conn, "INSERT INTO {t_mood__runs} (since) VALUES ($1)", since)
    return {"rows": 1}


async def derive(pool, since, config):
    await asyncio.sleep(0.05)
    return {"since": since.isoformat() if since else None}


async def explode(pool, since, config):
    raise RuntimeError("profile service down")


class Building(LayerBase):
    """A layer whose two jobs make and use one table of its own."""

    name = "mood"
    version = "1.0.0"

    def __init__(self, *, second=derive, extra=()) -> None:
        self.second = second
        self.extra = extra

    def migrations(self):
        return [INIT]

    def tables(self):
        return ["runs"]

    def jobs(self):
        return [Job("collect", collect),
                Job("derive", self.second, ("collect",))] + list(self.extra)


def layer(*, second=derive, extra=()) -> Building:
    return Building(second=second, extra=extra)


@pytest.fixture()
async def clean_layer(integration_env, monkeypatch):
    pool = integration_env["pool"]
    for var in (registry.ENV_LAYERS, registry.ENV_STRICT, registry.ENV_PATHS,
                "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    await _wipe(pool)
    try:
        yield pool
    finally:
        registry.reset_registered()
        await _wipe(pool)


async def _wipe(pool) -> None:
    await pool.execute("DROP SCHEMA IF EXISTS ext_mood CASCADE")
    for table in (storage.TRACKER_TABLE, jobs.JOBS_TABLE):
        if await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", table):
            await pool.execute(f"DELETE FROM {table} WHERE layer = 'mood'")


async def record(pool, job: str):
    return await pool.fetch(
        f"SELECT started_at, ok, detail FROM {jobs.JOBS_TABLE}"
        " WHERE layer = 'mood' AND job = $1 ORDER BY started_at", job)


async def a_bound(pool, a_layer) -> object:
    """The layer as the registry binds it, its migrations applied."""
    await storage.migrate(pool, a_layer)
    return (await registry.build_registry(pool, [a_layer])).layers[0]


# --- the runs and their record ------------------------------------------------------


async def test_a_first_build_runs_every_job_from_the_start_and_records_it(clean_layer):
    pool = clean_layer
    bound = await a_bound(pool, layer())

    runs = await jobs.run(pool, bound)

    assert [(r.name, r.ok, r.since) for r in runs] == [
        ("collect", True, None), ("derive", True, None)]
    assert [r["detail"] for r in await record(pool, "derive")] == ['{"since": null}']
    assert await pool.fetchval("SELECT count(*) FROM ext_mood.runs WHERE since IS NULL") == 1


async def test_the_next_build_hands_each_job_the_start_of_its_own_last_run(clean_layer):
    pool = clean_layer
    bound = await a_bound(pool, layer())

    await jobs.run(pool, bound)
    first_start = (await record(pool, "collect"))[0]["started_at"]
    second = await jobs.run(pool, bound)
    full = await jobs.run(pool, bound, full=True)

    assert second[0].since == first_start and second[1].since is not None
    assert await pool.fetchval(
        "SELECT count(*) FROM ext_mood.runs WHERE since = $1", first_start) == 1
    assert [r.since for r in full] == [None, None]
    assert len(await record(pool, "collect")) == 3
    assert await jobs.last_success(pool, "mood", "collect") == (await record(pool, "collect"))[-1][
        "started_at"]


async def test_a_job_that_fails_ends_the_build_and_is_recorded_as_it_ended(clean_layer):
    pool = clean_layer
    late = Job("after", derive, ("derive",))
    bound = await a_bound(pool, layer(second=explode, extra=(late,)))

    runs = await jobs.run(pool, bound)

    assert [(r.name, r.ok) for r in runs] == [("collect", True), ("derive", False)]
    assert runs[-1].detail == "RuntimeError('profile service down')"
    rows = await record(pool, "derive")
    assert [(r["ok"], r["detail"]) for r in rows] == [
        (False, "RuntimeError('profile service down')")]
    assert await record(pool, "after") == []


async def test_two_builds_of_one_layer_do_not_overlap(clean_layer):
    pool = clean_layer
    bound = await a_bound(pool, layer())

    await asyncio.gather(jobs.run(pool, bound), jobs.run(pool, bound))

    starts = sorted(r["started_at"] for r in await record(pool, "collect"))
    others = sorted(r["started_at"] for r in await record(pool, "derive"))
    # the second build's first job began only once the first build's last
    # job had started (and it sleeps before it ends)
    assert starts[1] >= others[0]


# --- the command --------------------------------------------------------------------


@pytest.fixture()
def dsn(integration_dsn):
    return integration_dsn


async def run_cli(*argv: str) -> int:
    return await asyncio.to_thread(cli.main, list(argv))


async def test_the_build_command_end_to_end(clean_layer, dsn, monkeypatch, capsys):
    registry.register(layer())
    monkeypatch.setenv("DATABASE_URL", dsn)
    assert await run_cli("layers", "migrate") == 0
    capsys.readouterr()

    assert await run_cli("layers", "build") == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("mood.collect: ok in ") and lines[0].endswith("(full)")
    assert lines[0].split(":")[0] == "mood.collect"

    assert await run_cli("layers", "build") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("mood.derive: ok in ") and "(since 20" in lines[1]

    assert await run_cli("layers", "build", "--job", "derive") == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


async def test_the_build_command_says_what_a_failed_job_raised(
        clean_layer, dsn, monkeypatch, capsys):
    registry.register(layer(second=explode))
    monkeypatch.setenv("DATABASE_URL", dsn)
    assert await run_cli("layers", "migrate") == 0
    capsys.readouterr()

    assert await run_cli("layers", "build") == 1

    out = capsys.readouterr().out
    assert "mood.derive: FAILED in " in out
    assert out.rstrip().endswith("RuntimeError('profile service down')")


async def test_the_build_command_needs_the_migrations_first(clean_layer, dsn, monkeypatch, capsys):
    registry.register(layer())
    monkeypatch.setenv("DATABASE_URL", dsn)

    assert await run_cli("layers", "build") == 2

    assert "cine-rec layers migrate" in capsys.readouterr().err
