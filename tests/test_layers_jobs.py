"""The build jobs of a layer (`cine_rec_engine/layers/jobs.py`, and the
command that runs them): the order, the watermark each job runs with,
what is recorded, and what a failure stops.

No database here: a connection double holds the jobs table. The real
table runs in tests/integration/test_layers_jobs_live.py."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import asyncpg
import pytest

from cine_rec_engine import cli
from cine_rec_engine.layers import Job, registry as reg
from cine_rec_engine.layers import jobs
from layer_stubs import StubLayer

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


# --- a database double ------------------------------------------------------------


class JobDb:
    def __init__(self) -> None:
        self.table = False
        self.rows: list = []        # one dict per run
        self.locked: list = []      # the lock keys, taken and given back
        self.log: list = []


class Conn:
    def __init__(self, db: JobDb) -> None:
        self.db = db

    async def execute(self, sql: str, *args):
        text = " ".join(sql.split())
        self.db.log.append((text, args))
        if text.startswith("SELECT pg_advisory_lock"):
            self.db.locked.append(args[0])
        elif text.startswith("SELECT pg_advisory_unlock"):
            assert self.db.locked and self.db.locked[-1] == args[0], "unlocked what was not held"
            self.db.locked.pop()
        elif text.startswith(f"CREATE TABLE IF NOT EXISTS {jobs.JOBS_TABLE}"):
            self.db.table = True
        elif text.startswith(f"INSERT INTO {jobs.JOBS_TABLE}"):
            keys = ("layer", "job", "started_at", "finished_at", "ok", "detail")
            self.db.rows.append(dict(zip(keys, args)))
        else:
            raise AssertionError(f"not a statement this double knows: {text}")

    async def fetchval(self, sql: str, *args):
        if not self.db.table:
            raise asyncpg.UndefinedTableError('relation "cine_rec_layer_jobs" does not exist')
        assert "max(started_at)" in sql and "AND ok" in sql
        mine = [r for r in self.db.rows
                if r["layer"] == args[0] and r["job"] == args[1] and r["ok"]]
        return max((r["started_at"] for r in mine), default=None)


class Pool:
    def __init__(self, db: JobDb) -> None:
        self.db = db

    def acquire(self):
        pool = self

        class _Lease:
            async def __aenter__(self):
                return Conn(pool.db)

            async def __aexit__(self, *exc):
                return False

        return _Lease()

    async def close(self) -> None:
        return None


def job(name, result=None, error=None, *, depends=(), sync=False):
    """A job that notes what it was given — the pool, its watermark, the
    layer's config — and answers `result`, or raises `error`."""
    calls: list = []

    def run(pool, since, config):
        calls.append((pool, since, dict(config)))
        if error is not None:
            raise error
        return {"built": name} if result is None else result

    async def arun(pool, since, config):
        return run(pool, since, config)

    return Job(name, arun if not sync else run, tuple(depends)), calls


def clock(monkeypatch, *stamps: datetime):
    """`_now` answers these in order, then keeps the last."""
    import itertools

    give = itertools.chain(stamps, itertools.repeat(stamps[-1]))
    monkeypatch.setattr(jobs, "_now", lambda: next(give))


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG",
                "CINE_REC_LAYERS_BUDGET_MS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    yield


# --- the order ---------------------------------------------------------------------


def test_jobs_run_after_what_they_depend_on_in_the_order_declared_among_equals():
    export, _ = job("export")
    fit_topics, _ = job("fit_topics", depends=("export",))
    profiles, _ = job("profiles", depends=("fit_topics",))
    dna, _ = job("dna", depends=("profiles",))
    kindred, _ = job("kindred", depends=("profiles",))
    layer = StubLayer("person_dna", jobs=(dna, kindred, profiles, fit_topics, export))
    assert [j.name for j in jobs.order_of(layer)] == [
        "export", "fit_topics", "profiles", "dna", "kindred"]
    assert jobs.order_of(StubLayer("mood")) == ()


# --- running -----------------------------------------------------------------------


async def test_a_first_run_gives_every_job_a_full_build_and_records_it(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    clock(monkeypatch, T0, T0 + timedelta(seconds=2), T0 + timedelta(seconds=3),
          T0 + timedelta(seconds=9))
    export, export_calls = job("export")
    profiles, profile_calls = job("profiles", depends=("export",), result={"rows": 12})
    registry = await reg.build_registry(None, [StubLayer("mood", jobs=(profiles, export))])
    bound = registry.layers[0]

    runs = await jobs.run(pool, bound)

    assert [(r.name, r.ok, r.since) for r in runs] == [
        ("export", True, None), ("profiles", True, None)]
    assert [(r.seconds, r.detail) for r in runs] == [
        (2.0, json.dumps({"built": "export"})), (6.0, json.dumps({"rows": 12}))]
    assert export_calls == [(pool, None, {})] and profile_calls == [(pool, None, {})]
    assert [(r["layer"], r["job"], r["ok"]) for r in db.rows] == [
        ("mood", "export", True), ("mood", "profiles", True)]
    assert db.rows[0]["started_at"] == T0 and db.rows[0]["finished_at"] == T0 + timedelta(seconds=2)
    # one lock around the whole build, the table made before it, nothing held after
    assert db.log[0][0].startswith(f"CREATE TABLE IF NOT EXISTS {jobs.JOBS_TABLE}")
    assert db.locked == []
    assert [t for t, _ in db.log if t.startswith("SELECT pg_advisory_lock")] == [
        "SELECT pg_advisory_lock(hashtext($1))"]


async def test_the_next_run_gives_each_job_the_start_of_its_own_last_success(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    t1 = T0 + timedelta(hours=1)
    clock(monkeypatch, T0, T0 + timedelta(seconds=5), t1, t1 + timedelta(seconds=5))
    export, export_calls = job("export")
    profiles, profile_calls = job("profiles", depends=("export",), sync=True)
    layer = StubLayer("mood", jobs=(export, profiles))
    bound = (await reg.build_registry(None, [layer])).layers[0]
    await jobs.run(pool, bound)

    clock(monkeypatch, t1, t1 + timedelta(seconds=1), t1 + timedelta(seconds=2))
    runs = await jobs.run(pool, bound)

    assert export_calls[1][1] == T0  # the start of its last run, not its end
    assert profile_calls[1][1] == t1  # its own last start, not its dependency's
    assert all(r.since is not None for r in runs)
    assert len(db.rows) == 4


async def test_a_full_build_ignores_what_ran_before(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    clock(monkeypatch, T0, T0, T0, T0)
    export, export_calls = job("export")
    bound = (await reg.build_registry(None, [StubLayer("mood", jobs=(export,))])).layers[0]
    await jobs.run(pool, bound)
    await jobs.run(pool, bound, full=True)

    assert [c[1] for c in export_calls] == [None, None]


async def test_a_layer_config_reaches_its_jobs(monkeypatch, tmp_path):
    path = tmp_path / "layers.json"
    path.write_text(json.dumps({"mood": {"config": {"min_credits": 3}}}))
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(path))
    export, export_calls = job("export")
    bound = (await reg.build_registry(None, [StubLayer("mood", jobs=(export,))])).layers[0]
    await jobs.run(Pool(JobDb()), bound)
    [(pool, since, config)] = export_calls
    assert pool is not None and since is None and config == {"min_credits": 3}


async def test_only_the_named_jobs_run_and_their_dependencies_count_as_they_stand(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    clock(monkeypatch, T0, T0, T0, T0)
    export, export_calls = job("export")
    profiles, profile_calls = job("profiles", depends=("export",))
    bound = (await reg.build_registry(None, [StubLayer("mood", jobs=(export, profiles))])).layers[0]
    await jobs.run(pool, bound)
    export_calls.clear()
    profile_calls.clear()

    runs = await jobs.run(pool, bound, only=["profiles"])

    assert [r.name for r in runs] == ["profiles"] and export_calls == []
    assert profile_calls[0][1] == T0  # its own watermark, its dependency untouched


# --- a failure ---------------------------------------------------------------------


async def test_a_job_that_fails_ends_the_build_there_and_is_recorded_as_failed(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    clock(monkeypatch, T0, T0, T0, T0)
    export, _ = job("export")
    broken, _ = job("broken", depends=("export",), error=RuntimeError("out of memory"))
    never, never_calls = job("profiles", depends=("broken",))
    unaligned, unaligned_calls = job("unrelated")
    bound = (await reg.build_registry(
        None, [StubLayer("mood", jobs=(export, broken, never, unaligned))])).layers[0]

    runs = await jobs.run(pool, bound)

    assert [(r.name, r.ok) for r in runs] == [("export", True), ("broken", False)]
    assert runs[-1].detail == "RuntimeError('out of memory')"
    assert never_calls == [] and unaligned_calls == []  # nothing after the failure
    assert [(r["job"], r["ok"]) for r in db.rows] == [("export", True), ("broken", False)]
    assert db.locked == []  # given back on the way out


async def test_after_a_failure_the_watermark_is_still_the_last_success(monkeypatch):
    db = JobDb()
    pool = Pool(db)
    t1 = T0 + timedelta(hours=1)
    clock(monkeypatch, T0, T0, t1, t1, t1 + timedelta(hours=1), t1 + timedelta(hours=1))
    export, export_calls = job("export")
    bound = (await reg.build_registry(None, [StubLayer("mood", jobs=(export,))])).layers[0]
    await jobs.run(pool, bound)
    db.rows.append({"layer": "mood", "job": "export", "started_at": t1, "finished_at": t1,
                    "ok": False, "detail": "boom"})


    await jobs.run(pool, bound)

    assert export_calls[-1][1] == T0 and len(db.rows) == 3


async def test_a_long_report_is_cut_to_what_the_record_holds(monkeypatch):
    clock(monkeypatch, T0, T0)
    export, _ = job("export", result={"log": "x" * 10_000})
    bound = (await reg.build_registry(None, [StubLayer("mood", jobs=(export,))])).layers[0]
    runs = await jobs.run(Pool(JobDb()), bound)
    assert len(runs[0].detail) == 4000 and runs[0].detail.endswith("...")


async def test_what_a_job_cannot_be_asked_out_of_a_database_that_has_no_table_yet():
    assert await jobs.last_success(Pool(JobDb()), "mood", "export") is None
    pool = Pool(JobDb())

    class Asking(Pool):
        def acquire(self):
            raise AssertionError("a full build asks nothing")

    assert await jobs.since_for(Asking(pool.db), "mood", "export", full=True) is None


# --- the command -------------------------------------------------------------------


def test_the_parser_knows_build():
    parser = cli.build_parser()
    assert parser.parse_args(["layers", "build"]).fn.__name__ == "cmd_layers_build"
    args = parser.parse_args(["layers", "build", "mood", "--full", "--job", "a", "--job", "b"])
    assert (args.name, args.full, args.job) == ("mood", True, ["a", "b"])


async def pool_of(args) -> Pool:
    return Pool(JobDb())


def built(monkeypatch, *, layers=(), runs=None):
    """`build` over doubles: the layers `build_registry` loads, and what
    running a layer's jobs answers, per layer name."""
    async def build(pool=None, code_layers=(), check_migrations=True):
        return SimpleNamespace(layers=tuple(layers))

    async def running(pool, bound, *, full=False, only=None):
        running.asked.append((bound.name, full, only))
        return runs[bound.name]

    running.asked = []
    monkeypatch.setattr(cli, "_pool", pool_of)
    monkeypatch.setattr(reg, "build_registry", build)
    monkeypatch.setattr(jobs, "run", running)
    return running


def a_run(name, ok=True, since=None, seconds=1.5, detail="{}"):
    return jobs.JobRun(name, ok, since, seconds, detail)


async def test_build_reports_each_run_and_the_watermark_it_ran_with(monkeypatch, capsys):
    asked = built(monkeypatch, layers=(SimpleNamespace(name="mood"),),
                  runs={"mood": [a_run("export", seconds=2.25), a_run("profiles", since=T0)]})
    args = SimpleNamespace(dsn=None, name=None, full=False, job=None)

    assert await cli.cmd_layers_build(args) == 0

    assert capsys.readouterr().out.splitlines() == [
        "mood.export: ok in 2.2s (full)",
        "mood.profiles: ok in 1.5s (since 2026-12-20T12:00:00+00:00)"]
    assert asked.asked == [("mood", False, None)]


async def test_build_passes_the_full_flag_and_the_jobs_down(monkeypatch, capsys):
    asked = built(monkeypatch, layers=(SimpleNamespace(name="mood"),),
                  runs={"mood": [a_run("profiles")]})
    args = SimpleNamespace(dsn=None, name="mood", full=True, job=["profiles"])
    assert await cli.cmd_layers_build(args) == 0
    assert asked.asked == [("mood", True, ["profiles"])]


async def test_a_failed_job_fails_the_command_and_shows_why(monkeypatch, capsys):
    built(monkeypatch, layers=(SimpleNamespace(name="mood"),), runs={"mood": [
        a_run("export"), a_run("profiles", ok=False, detail="RuntimeError('oom')")]})
    args = SimpleNamespace(dsn=None, name=None, full=False, job=None)

    assert await cli.cmd_layers_build(args) == 1

    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "mood.profiles: FAILED in 1.5s (full) — RuntimeError('oom')"


async def test_a_layer_with_nothing_to_run_is_said_and_is_no_failure(monkeypatch, capsys):
    built(monkeypatch, layers=(SimpleNamespace(name="quiet"),), runs={"quiet": []})
    args = SimpleNamespace(dsn=None, name=None, full=False, job=None)
    assert await cli.cmd_layers_build(args) == 0
    assert capsys.readouterr().out.strip() == "quiet: no job to run"


async def test_a_named_job_that_does_not_exist_fails_the_command(monkeypatch, capsys):
    built(monkeypatch, layers=(SimpleNamespace(name="mood"),), runs={"mood": []})
    args = SimpleNamespace(dsn=None, name=None, full=False, job=["nobody"])
    assert await cli.cmd_layers_build(args) == 1
    assert "mood: no job is named nobody" in capsys.readouterr().err


async def test_build_takes_one_layer_and_says_when_no_enabled_layer_carries_the_name(
        monkeypatch, capsys):
    built(monkeypatch, layers=(SimpleNamespace(name="mood"),), runs={"mood": [a_run("export")]})
    args = SimpleNamespace(dsn=None, name="calm", full=False, job=None)
    assert await cli.cmd_layers_build(args) == 1
    assert "no enabled layer is named 'calm'" in capsys.readouterr().err

    built(monkeypatch, layers=(), runs={})
    assert await cli.cmd_layers_build(SimpleNamespace(**{**vars(args), "name": None})) == 0
    assert "no layer is enabled" in capsys.readouterr().out


async def test_build_cannot_run_what_the_startup_check_refused(monkeypatch, capsys):
    from cine_rec_engine.layers import LayerError

    async def refusing(pool=None, code_layers=(), check_migrations=True):
        raise LayerError("layers failed to load\n  - mood: migrations: 1 migration(s) not applied")

    monkeypatch.setattr(cli, "_pool", pool_of)
    monkeypatch.setattr(reg, "build_registry", refusing)
    args = SimpleNamespace(dsn=None, name=None, full=False, job=None)
    assert await cli.cmd_layers_build(args) == 2
    assert "not applied" in capsys.readouterr().err
