"""Running layer hooks (cine_rec_engine/layers/runtime.py): what a layer
sees, how long it gets, and what happens when it fails.

Rules that depend on the clock use a fake one, so they do not flake on a
loaded machine. The rules that depend on real waiting — a hook that
sleeps past its budget — use generous margins.
"""

from __future__ import annotations

import asyncio
import datetime
import time
from dataclasses import replace

import pytest
from loguru import logger

from cine_rec_engine import metrics
from cine_rec_engine.layers import LayerRegistry, LayerRuntime, LayerValueError, json_safe
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.config import parse_section
from cine_rec_engine.layers.runtime import (
    BREAKER_FAILURES_IN_A_ROW,
    BREAKER_MIN_CALLS,
    BREAKER_OPEN_S,
    BREAKER_WINDOW_S,
    HOOK_BUDGET_MS,
    ReadOnlyPool,
    env_request_budget_ms,
)
from cine_rec_engine.similar.resolve import resolve_request
from layer_stubs import StubLayer


class Clock:
    """A monotonic clock the test moves by hand (seconds)."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def bound(name: str = "mood", **parts):
    """A validated, bound layer with the given parts. Its hooks get a
    30-second budget, so under a fake clock the real `wait_for` timer of a
    test call never fires; the tests about real limits pass their own
    settings."""
    layer = (await reg.build_registry(None, [StubLayer(name, **parts)])).layers[0]
    return replace(layer, settings=parse_section(name, {"timeout_ms": 30_000}))


def runtime(clock=None, budget_ms: float = 40_000.0, req=None) -> LayerRuntime:
    """A runtime on a fake clock with a 40-second request budget, unless
    the test asks for real time."""
    rt = LayerRuntime(budget_ms, clock or Clock())
    rt._req = req if req is not None else resolve_request(1, user_id=42)
    return rt


def run_of(rt: LayerRuntime):
    return rt.run(None, rt._req)


async def returning(value):
    async def hook(*args):
        return value

    return hook


def hook_stats(layer="mood", hook="enricher:data") -> dict:
    return metrics.snapshot()["layers"][layer][hook]


@pytest.fixture(autouse=True)
def fresh_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- json_safe ------------------------------------------------------------


def test_json_passes_through_and_tuples_become_lists():
    value = {"a": [1, 2.5, True, None, "x"], "b": {"c": (1, 2)}}
    got = json_safe(value)
    assert got == {"a": [1, 2.5, True, None, "x"], "b": {"c": [1, 2]}}
    assert type(got["b"]["c"]) is list


@pytest.mark.parametrize("value, message", [
    (float("nan"), "ext: nan is not a JSON number"),
    (float("inf"), "ext: inf is not a JSON number"),
    ({1, 2}, "ext: set is not JSON"),
    (datetime.datetime(2026, 12, 20), "ext: datetime is not JSON"),
    (b"bytes", "ext: bytes is not JSON"),
    ({7: "x"}, "ext: key 7 is not a string"),
    ({"vec": [1.0, {"inner": object()}]}, "ext.vec[1].inner: object is not JSON"),
    ([0, 0, 0, (1, {2: "x"})], "ext[3][1]: key 2 is not a string"),
])
def test_what_the_cache_cannot_hold_is_refused_with_its_place(value, message):
    with pytest.raises(LayerValueError) as e:
        json_safe(value, "ext")
    assert str(e.value) == message


# --- the read-only pool -----------------------------------------------------


class Row:
    """Like an asyncpg Record: a mapping that is not a dict."""

    def __init__(self, **values) -> None:
        self._d = values

    def keys(self):
        return self._d.keys()

    def __getitem__(self, key):
        return self._d[key]


class FakeConn:
    def __init__(self, log: list, error: Exception = None) -> None:
        self.log = log
        self.error = error

    def transaction(self, readonly: bool = False):
        self.log.append(("transaction", readonly))
        log = self.log

        class _In:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *exc):
                log.append(("end", exc[0] is not None))
                return False

        return _In()

    async def execute(self, sql: str, *args) -> None:
        self.log.append(("execute", sql))

    async def fetch(self, sql: str, *args, timeout=None):
        self.log.append(("fetch", sql, args, timeout))
        if self.error:
            raise self.error
        return [Row(id=1, name="a"), Row(id=2, name="b")]

    async def fetchrow(self, sql: str, *args, timeout=None):
        self.log.append(("fetchrow", sql, args, timeout))
        return None if self.error else Row(id=1)

    async def fetchval(self, sql: str, *args, timeout=None):
        self.log.append(("fetchval", sql, args, timeout))
        return 7


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    def acquire(self):
        pool = self

        class _Lease:
            async def __aenter__(self):
                return pool.conn

            async def __aexit__(self, *exc):
                pool.conn.log.append(("release", exc[0] is not None))
                return False

        return _Lease()


async def test_every_statement_is_its_own_read_only_transaction_with_a_timeout():
    log: list = []
    pool = ReadOnlyPool(FakePool(FakeConn(log)), None, 0.02)
    rows = await pool.fetch("SELECT * FROM t WHERE id = $1", 7)
    assert rows == [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]  # Records become dicts
    assert log == [
        ("transaction", True),
        ("execute", "SET LOCAL statement_timeout = 20"),
        ("fetch", "SELECT * FROM t WHERE id = $1", (7,), None),
        ("end", False),
        ("release", False),
    ]


async def test_a_db_role_is_set_inside_each_transaction():
    log: list = []
    pool = ReadOnlyPool(FakePool(FakeConn(log)), "reader", 0.02)
    await pool.fetchval("SELECT 1", timeout=5)
    assert log[1] == ("execute", "SET LOCAL statement_timeout = 20; SET LOCAL ROLE reader")
    assert log[2] == ("fetchval", "SELECT 1", (), 5)  # a caller's timeout is forwarded


async def test_two_statements_do_not_share_a_transaction():
    log: list = []
    pool = ReadOnlyPool(FakePool(FakeConn(log)), None, 0.02)
    await pool.fetch("SELECT 1")
    assert await pool.fetchrow("SELECT 2") == {"id": 1}
    assert [entry[0] for entry in log].count("transaction") == 2
    assert [entry[0] for entry in log].count("end") == 2


async def test_the_timeout_is_a_whole_number_of_milliseconds_and_never_zero():
    log: list = []
    await ReadOnlyPool(FakePool(FakeConn(log)), None, 0.000002).fetch("SELECT 1")
    assert log[1] == ("execute", "SET LOCAL statement_timeout = 1")
    await ReadOnlyPool(FakePool(FakeConn(log)), None, 0.0201).fetch("SELECT 1")
    assert log[6] == ("execute", "SET LOCAL statement_timeout = 21")


async def test_an_error_inside_the_statement_ends_the_transaction_and_propagates():
    log: list = []
    conn = FakeConn(log, error=RuntimeError("relation does not exist"))
    with pytest.raises(RuntimeError, match="relation does not exist"):
        await ReadOnlyPool(FakePool(conn), None, 0.02).fetch("SELECT * FROM nope")
    assert ("end", True) in log and ("release", True) in log


async def test_acquire_hands_out_a_connection_that_can_only_read():
    pool = ReadOnlyPool(FakePool(FakeConn([])), None, 0.02)
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT 1") == 7
        assert await conn.fetchrow("SELECT 1") == {"id": 1}
        assert len(await conn.fetch("SELECT 1")) == 2
        with pytest.raises(PermissionError, match="READ ONLY"):
            await conn.execute("DELETE FROM tmdb_media")
        for name in ("executemany", "copy_records_to_table", "set_type_codec"):
            assert not hasattr(conn, name)  # nothing to write with, not even by mistake


# --- budgets ----------------------------------------------------------------


def test_each_kind_has_its_budget_and_a_layer_can_replace_all_of_them():
    rt = LayerRuntime()
    plain = parse_section("mood", {})
    # channel, enricher, features, reranker, describe
    assert [rt.budget_ms(plain, kind) for kind in HOOK_BUDGET_MS] == [30.0, 20.0, 10.0, 5.0, 5.0]
    heavy = parse_section("mood", {"timeout_ms": 250})
    assert {rt.budget_ms(heavy, kind) for kind in HOOK_BUDGET_MS} == {250.0}


def test_the_request_budget_comes_from_the_environment_at_build_time(monkeypatch):
    monkeypatch.delenv("CINE_REC_LAYERS_BUDGET_MS", raising=False)
    assert env_request_budget_ms() == 40.0
    monkeypatch.setenv("CINE_REC_LAYERS_BUDGET_MS", " 120 ")
    assert env_request_budget_ms() == 120.0
    assert LayerRegistry.EMPTY.request_budget_ms == 40.0  # the shared one never reads env
    for bad in ("0", "-5", "abc", "nan"):
        monkeypatch.setenv("CINE_REC_LAYERS_BUDGET_MS", bad)
        with pytest.raises(ValueError, match="CINE_REC_LAYERS_BUDGET_MS="):
            env_request_budget_ms()


async def test_the_registry_carries_the_budget(monkeypatch):
    monkeypatch.setenv("CINE_REC_LAYERS_BUDGET_MS", "90")
    registry = await reg.build_registry(None, [StubLayer("mood")])
    assert registry.request_budget_ms == 90.0
    assert registry.runtime.request_budget_ms == 90.0


async def test_the_budget_is_shared_by_the_hooks_of_one_request():
    """Two hooks that take 30 and 10 seconds of a 40-second budget leave
    nothing for a third — which is skipped before it runs."""
    clock = Clock()
    layer = await bound()
    run = run_of(runtime(clock))

    def takes(seconds):
        async def hook(*args):
            clock.advance(seconds)
            return "ok"

        return hook

    assert await run.call(layer, "channel:c", "channel", takes(30.0)) == "ok"
    # 10 seconds are left: the next hook gets those, not its own 30.
    assert await run.call(layer, "enricher:data", "enricher", takes(10.0)) == "ok"
    async def late(*args):
        called.append(1)
        return "ran"

    called = []
    assert await run.call(layer, "reranker:r", "reranker", late) is None
    assert called == []  # nothing left: skipped before it ran
    assert run.degraded and run.failures == ["mood/reranker:r: budget"]
    assert hook_stats("mood", "reranker:r")["budget"] == 1
    assert hook_stats("mood", "reranker:r")["error"] == 0  # a skip is not the hook's fault
    assert hook_stats("mood", "enricher:data")["ok"] == 1  # and the ones that ran were counted
    assert run.spent == pytest.approx(40.0)


async def test_the_cores_own_time_between_two_hooks_is_not_charged():
    """Between the seeds' Enrichers (stage 3) and the candidates' (stage 6)
    the core recalls and filters — 50 ms and more on a real catalog. While
    that time counted against the layers' budget, every hook after it was
    skipped as `budget`, and a layer with a seed-side Enricher or a
    recall channel never scored."""
    clock = Clock()
    layer = await bound()
    run = run_of(runtime(clock, budget_ms=40.0))

    async def quick(*args):           # an async hook that takes 3 ms
        clock.advance(0.003)
        return "ok"

    def sync(value):                  # a sync one that takes 3 ms
        def hook(*args):
            clock.advance(0.003)
            return value
        return hook

    assert await run.call(layer, "enricher:seeds", "enricher", quick) == "ok"
    clock.advance(0.060)              # the core recalls and filters
    assert await run.call(layer, "enricher:data", "enricher", quick) == "ok"
    clock.advance(0.080)              # ...and scores
    assert await run.call_sync(layer, "features", "features", sync([[0.5]])) == [[0.5]]
    clock.advance(0.030)              # ...and reranks
    assert await run.call_sync(layer, "reranker:r", "reranker", sync([1]), [1]) == [1]

    assert not run.degraded and run.failures == []
    assert run.spent == pytest.approx(0.003 * 4)   # the hooks' time alone: 170 ms of core


async def test_a_run_does_nothing_until_a_hook_is_called():
    run = run_of(runtime())
    assert not run.degraded and run.failures == []


# --- failures ---------------------------------------------------------------


async def test_a_hook_that_raises_returns_the_default_and_degrades_the_answer():
    layer = await bound()
    run = run_of(runtime())
    contexts = []

    async def boom(ctx):
        contexts.append(ctx)
        raise RuntimeError("relation does not exist")

    assert await run.call(layer, "enricher:data", "enricher", boom, "the ctx", default={}) == {}
    assert contexts == ["the ctx"]  # the hook ran, with what it was given
    assert run.degraded and run.failures == ["mood/enricher:data: error"]
    assert hook_stats()["error"] == 1


async def test_a_slow_async_hook_is_cut_off_at_its_budget():
    layer = await bound()
    run = run_of(runtime(time.monotonic, budget_ms=40.0, req=resolve_request(1)))  # real time
    finished = []

    async def slow(*args):
        await asyncio.sleep(0.5)
        finished.append(1)

    started = time.perf_counter()
    assert await run.call(layer, "enricher:data", "enricher", slow, default={}) == {}
    assert time.perf_counter() - started < 0.3  # the 20 ms budget, not the hook's 500 ms
    await asyncio.sleep(0)  # let the cancelled hook unwind
    assert finished == []  # and it never completed
    assert run.failures == ["mood/enricher:data: timeout"]
    assert hook_stats()["timeout"] == 1


async def test_a_hook_own_timeout_is_an_error_not_a_budget_timeout():
    layer = await bound()
    run = run_of(runtime())
    seen = []

    async def raises_timeout(*args):
        seen.append(1)
        raise asyncio.TimeoutError("statement timeout")

    assert await run.call(layer, "enricher:data", "enricher", raises_timeout) is None
    assert seen == [1]
    assert run.failures == ["mood/enricher:data: error"]


async def test_check_turns_a_bad_shape_into_a_shape_failure():
    layer = await bound()
    run = run_of(runtime())
    bad = await returning({"vec": {1, 2}})  # a set: the cache could not hold it
    got = await run.call(layer, "enricher:data", "enricher", bad, check=json_safe, default={})
    assert got == {}
    assert run.failures == ["mood/enricher:data: shape"]
    assert hook_stats()["shape"] == 1

    good = await returning({"vec": [1.0, 2.0]})
    assert await run.call(layer, "enricher:data", "enricher", good, check=json_safe) == {
        "vec": [1.0, 2.0]}


async def test_a_sync_hook_that_overruns_is_zeroed():
    layer = replace(await bound(), settings=parse_section("mood", {}))  # the default 10 ms
    run = run_of(runtime(time.monotonic, budget_ms=40.0, req=resolve_request(1)))

    def slow(*args):
        time.sleep(0.05)  # compute_batch has 10 ms
        return "late"

    assert await run.call_sync(layer, "features", "features", slow, default=[]) == []
    assert run.failures == ["mood/features: overrun"]
    assert hook_stats(hook="features")["overrun"] == 1


async def test_an_offloaded_hook_is_abandoned_when_it_overruns():
    layer = replace(await bound(), settings=parse_section("mood", {}))  # the default 10 ms
    run = run_of(runtime(time.monotonic, budget_ms=40.0, req=resolve_request(1)))

    def slow(*args):
        time.sleep(0.5)
        return "late"

    started = time.perf_counter()
    got = await run.call_sync(layer, "features", "features", slow, default=[], offload=True)
    assert got == [] and time.perf_counter() - started < 0.3
    assert run.failures == ["mood/features: timeout"]
    await asyncio.sleep(0.6)  # let the abandoned thread finish before the loop closes


async def test_a_sync_hook_that_raises_or_breaks_its_shape_is_isolated():
    layer = await bound()
    run = run_of(runtime())
    rows = [{"tmdb_id": 1}]

    def boom(*args):
        raise ValueError("bad input")

    assert await run.call_sync(layer, "features", "features", boom, default=0) == 0
    assert run.failures == ["mood/features: error"]

    def same_rows_only(back):
        if len(back) != 1:
            raise LayerValueError("added a row")
        return back

    def adds_a_row(back):
        return back + [{"tmdb_id": 2}]

    assert await run.call_sync(layer, "reranker:r", "reranker", adds_a_row, rows,
                               default=None, check=same_rows_only) is None
    assert run.failures[-1] == "mood/reranker:r: shape"
    assert await run.call_sync(layer, "reranker:r", "reranker", list, rows,
                               default=None, check=same_rows_only) == rows


async def test_a_stage_can_report_a_failure_it_finds_later():
    layer = await bound()
    run = run_of(runtime())
    run.fail(layer, "reranker:r", "shape", "added a row")
    assert run.failures == ["mood/reranker:r: shape"]
    assert hook_stats(hook="reranker:r")["shape"] == 1


async def test_a_cancelled_request_is_not_a_layer_failure():
    layer = await bound()
    run = run_of(runtime())

    async def forever(*args):
        await asyncio.Event().wait()

    task = asyncio.ensure_future(run.call(layer, "channel:c", "channel", forever, default=[]))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "mood" not in metrics.snapshot()["layers"]


async def test_a_failure_is_logged_once_with_layer_hook_and_cause():
    messages = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        layer = await bound()
        run = run_of(runtime())

        async def boom(*args):
            raise RuntimeError("relation does not exist")

        await run.call(layer, "channel:c", "channel", boom, default=[])
    finally:
        logger.remove(handler)
    assert [m.strip() for m in messages] == [
        "layers: mood channel:c error: RuntimeError('relation does not exist')"]


# --- the circuit breaker ------------------------------------------------------


async def failing(run, layer, hook="enricher:data", kind="enricher", exc=RuntimeError("down")):
    async def boom(*args):
        raise exc

    return await run.call(layer, hook, kind, boom, default={})


async def test_five_failures_in_a_row_switch_the_hook_off():
    clock = Clock()
    layer = await bound()
    rt = runtime(clock)
    calls = []

    async def counted(*args):
        calls.append(1)
        raise RuntimeError("down")

    for _ in range(BREAKER_FAILURES_IN_A_ROW):
        await run_of(rt).call(layer, "enricher:data", "enricher", counted, default={})
    assert len(calls) == BREAKER_FAILURES_IN_A_ROW
    for _ in range(3):  # the breaker outlives the request that tripped it
        assert await run_of(rt).call(layer, "enricher:data", "enricher", counted, default={}) == {}
    assert len(calls) == BREAKER_FAILURES_IN_A_ROW  # the hook is never reached
    run = run_of(rt)
    assert await failing(run, layer) == {} and run.failures == ["mood/enricher:data: open"]
    assert hook_stats()["open"] == 4
    assert hook_stats()["error"] == BREAKER_FAILURES_IN_A_ROW  # skips do not count as failures
    assert rt.open_circuits() == (("mood", "enricher:data"),)


async def test_after_the_open_period_one_call_is_a_trial():
    clock = Clock()
    layer = await bound()
    rt = runtime(clock)
    down = {"flag": True}

    async def flaky(*args):
        if down["flag"]:
            raise RuntimeError("down")
        return "up"

    for _ in range(BREAKER_FAILURES_IN_A_ROW):
        await run_of(rt).call(layer, "enricher:data", "enricher", flaky, default={})
    clock.advance(BREAKER_OPEN_S - 1)
    assert await run_of(rt).call(layer, "enricher:data", "enricher", flaky, default={}) == {}
    clock.advance(2)  # the period is over: the next call is a trial
    assert await run_of(rt).call(layer, "enricher:data", "enricher", flaky, default={}) == {}
    assert rt.open_circuits() == (("mood", "enricher:data"),)  # the trial failed: open again
    clock.advance(BREAKER_OPEN_S + 1)
    down["flag"] = False
    assert await run_of(rt).call(layer, "enricher:data", "enricher", flaky, default={}) == "up"
    assert rt.open_circuits() == ()  # the trial succeeded: closed
    assert await run_of(rt).call(layer, "enricher:data", "enricher", flaky, default={}) == "up"


@pytest.mark.parametrize("every, open_after", [
    (4, (("mood", "enricher:data"),)),  # 5 of 20 failed: more than a fifth
    (5, ()),                            # 4 of 20: exactly a fifth is not more
    (6, ()),                            # 3 of 20
])
async def test_the_rate_rule_needs_more_than_a_fifth_of_twenty_calls(every, open_after):
    layer = await bound()
    calls = {"n": 0}

    async def periodic(*args):
        calls["n"] += 1
        if calls["n"] % every == 0:
            raise RuntimeError("down")
        return "up"

    rt = runtime(Clock())
    for _ in range(BREAKER_MIN_CALLS):
        await run_of(rt).call(layer, "enricher:data", "enricher", periodic, default={})
    assert rt.open_circuits() == open_after


async def test_hooks_are_broken_separately_and_the_window_forgets():
    clock = Clock()
    layer = await bound()
    rt = runtime(clock)
    for _ in range(BREAKER_FAILURES_IN_A_ROW):
        await failing(run_of(rt), layer, "enricher:a")
    assert await run_of(rt).call(layer, "enricher:b", "enricher", await returning("up")) == "up"
    assert rt.open_circuits() == (("mood", "enricher:a"),)  # the other hook is untouched

    clock.advance(1000)
    assert rt.open_circuits() == ()  # nothing is open for good

    calls = {"n": 0}

    async def alternating(*args):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise RuntimeError("down")
        return "up"

    # Half of twenty calls fail, but minutes apart: never five minutes' worth.
    for _ in range(BREAKER_MIN_CALLS):
        await run_of(rt).call(layer, "enricher:b", "enricher", alternating, default={})
        clock.advance(BREAKER_WINDOW_S / 2.5)
    assert rt.open_circuits() == ()


# --- what a hook sees ---------------------------------------------------------


def user_request():
    return resolve_request(
        1, user_id=42, exclude={(1, "movie")}, user_context={"affinities": {"Drama": 1.0}},
        extra_candidates=[{"tmdb_id": 9, "media_type": "movie", "via": "knn"}])


async def test_a_layer_that_did_not_declare_it_sees_no_user():
    req = user_request()
    rt = runtime(req=req)
    layer = await bound()
    run = rt.run("pool", req, cache="cache")
    seen = run.request_for(layer)
    assert (seen.user_id, seen.exclude, seen.user_context) == (None, None, None)
    assert (seen.extra_candidates, seen.extra_factory) == (None, None)
    assert seen.tmdb_ids == [1] and seen.limit is None  # the rest of the request is there
    assert (req.user_id, req.exclude, req.user_context["affinities"]) == (
        42, {(1, "movie")}, {"Drama": 1.0})  # the engine's own request is untouched
    assert run.request_for(layer) is seen  # one copy per request, whatever asks for it


async def test_a_layer_that_declared_it_sees_the_request_itself():
    req = user_request()
    rt = runtime(req=req)
    reader = await bound(reads_user_data=True)
    assert rt.run("pool", req).request_for(reader) is req


async def test_the_context_carries_the_layers_own_settings():
    clock = Clock()
    layer = replace(await bound(), settings=parse_section(
        "mood", {"config": {"k": 1}, "db_role": "reader", "timeout_ms": 30}))
    req = user_request()
    run = runtime(clock, req=req).run("the pool", req, cache="cache")
    ctx = run.context(layer, 0.012)
    assert ctx.config == {"k": 1}
    assert ctx.cache == "cache"
    assert ctx.deadline == clock.now + 0.012
    assert ctx.table("tmdb_media") == "tmdb_media"
    assert ctx.fetch == ctx.pool.fetch  # the function form of the same pool
    assert ctx.pool._role == "reader" and ctx.pool._timeout_ms == 12
    assert ctx.request.user_id is None  # this layer did not declare that it reads users
