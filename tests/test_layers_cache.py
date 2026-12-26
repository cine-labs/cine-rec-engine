"""The cache with layers (RFC §9; `cine_rec_engine/layers/tokens.py` and
the two cache hooks): what the layers add to the key, how seldom a data
token is read, and how briefly a list that lacks a layer is kept.

The token tests build the key by hand; the pipeline tests at the end run
the snapshot harness's catalog over an in-memory cache."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace

import pytest

import pipeline_harness
from cine_rec_engine import metrics, service
from cine_rec_engine.similar.state import SimilarState
from cine_rec_engine.layers import hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.config import LayerSettings
from cine_rec_engine.layers import tokens
from cine_rec_engine.similar.resolve import build_cache_key, resolve_request
from layer_stubs import Enrich, NoopLayer, StubLayer
from test_similar_pipeline import COMPUTE, HIT, _NoCache

HEX = re.compile(r"^[0-9a-f]{12}$")
BIND = reg._bind


class Tokened(StubLayer):
    """A layer whose data token is whatever the test says, counted."""

    def __init__(self, token="", name="tokened", **parts) -> None:
        super().__init__(name, **parts)
        self.token = token
        self.reads = 0
        self.pools: list = []

    async def cache_token(self, pool):
        self.reads += 1
        self.pools.append(pool)
        if isinstance(self.token, Exception):
            raise self.token
        return self.token


async def key_of(*layers, weights=()) -> str:
    """The `ly` part for these layers, each bound with empty settings."""
    keeper = tokens.TokenKey(
        [BIND(layer, "code", getattr(layer, "settings", LayerSettings())) for layer in layers])
    return await keeper.value(object(), weights)


def clock_at(seconds: float):
    """A clock the test moves: `now[0]` is the time."""
    now = [seconds]
    return now, (lambda: now[0])


# --- the key the layers add ---------------------------------------------------------


async def test_the_part_is_twelve_hex_characters_over_what_the_layers_are():
    assert HEX.fullmatch(await key_of(Tokened("build-7"), NoopLayer()))


async def test_it_follows_the_layers_names_versions_tokens_and_settings():
    one = await key_of(Tokened("a", name="one"))
    assert one != await key_of(Tokened("a", name="two"))   # another layer
    assert one != await key_of(Tokened("b", name="one"))   # its data was rebuilt
    grown = Tokened("a", name="one")
    grown.version = "0.2.0"
    assert one != await key_of(grown)                      # it was upgraded
    keeper = tokens.TokenKey(
        [BIND(Tokened("a", name="one"), "code", LayerSettings(config={"k": 1}))])
    assert one != await keeper.value(object())             # its settings changed
    keeper = tokens.TokenKey(
        [BIND(Tokened("a", name="one"), "code", LayerSettings(timeout_ms=9))])
    assert one != await keeper.value(object())


async def test_it_follows_the_extension_weights_and_the_layers_order():
    a, b = Tokened("a", name="one"), Tokened("b", name="two")
    assert await key_of(a, b) != await key_of(b, a)
    assert await key_of(a, weights=(1.0, 0.0)) != await key_of(a, weights=(2.0, 0.0))


async def test_with_the_same_layers_and_weights_it_is_the_same():
    now, clock = clock_at(0.0)
    keeper = tokens.TokenKey([BIND(Tokened("a"), "code", LayerSettings())], clock=clock)
    assert await keeper.value(None) == await keeper.value(None)


async def test_no_layers_is_a_key_of_its_own():
    assert HEX.fullmatch(await tokens.TokenKey([]).value(None))


# --- how seldom the token is read ---------------------------------------------------


async def test_a_token_is_read_once_a_minute_however_many_requests():
    now, clock = clock_at(1000.0)
    layer = Tokened("build-1")
    keeper = tokens.TokenKey([BIND(layer, "code", LayerSettings())], clock=clock)
    pool = object()

    keys = {await keeper.value(pool) for _ in range(50)}
    now[0] += tokens.REFRESH_S - 0.001
    keys |= {await keeper.value(pool) for _ in range(50)}
    assert len(keys) == 1 and layer.reads == 1 and layer.pools == [pool]

    now[0] += 0.002  # a minute after it was read
    layer.token = "build-2"  # a build finished in between
    assert await keeper.value(pool) not in keys and layer.reads == 2


async def test_a_token_that_cannot_be_read_stays_what_it_was():
    now, clock = clock_at(0.0)
    layer = Tokened("build-1")
    keeper = tokens.TokenKey([BIND(layer, "code", LayerSettings())], clock=clock)
    good = await keeper.value(None)
    layer.token = ConnectionError("relation does not exist")
    now[0] += tokens.REFRESH_S + 1
    assert await keeper.value(None) == good  # no failure, and no churn of the key
    layer.token = None
    now[0] += tokens.REFRESH_S + 1
    assert await keeper.value(None) != good  # None is an empty token, not "keep the old one"


async def test_a_token_that_is_slow_to_read_stays_what_it_was(monkeypatch):
    monkeypatch.setattr(tokens, "READ_TIMEOUT_S", 0.02)
    now, clock = clock_at(0.0)
    layer = Tokened("build-1")
    keeper = tokens.TokenKey([BIND(layer, "code", LayerSettings())], clock=clock)
    good = await keeper.value(None)

    async def hang(pool):
        await asyncio.sleep(30)  # a query that never comes back

    layer.cache_token = hang
    now[0] += tokens.REFRESH_S + 1
    assert await keeper.value(None) == good  # the request is not held for the sleep


async def test_a_layer_without_the_hook_has_the_empty_token():
    class Bare:  # written before the hook existed
        name = "tokened"
        version = "1.0.0"

    bare = SimpleNamespace(layer=Bare(), name="tokened", version="1.0.0", settings=LayerSettings())
    assert await tokens.TokenKey([bare]).value(None) == await key_of(Tokened(""))


# --- the two hooks ------------------------------------------------------------------


async def test_without_a_layer_the_key_is_untouched():
    svc = SimpleNamespace(layers=reg.LayerRegistry.EMPTY)
    assert await hooks.cache_key(svc, "rec:155:v=3") == "rec:155:v=3"


async def test_the_part_joins_after_the_format_version():
    registry = await reg.build_registry(None, [Tokened("build-1")])
    svc = SimpleNamespace(layers=registry, pool=None)
    assert await hooks.cache_key(svc, "rec:155:v=3") == f"rec:155:v=3:ly={registry.tokens._last[1]}"


def test_a_list_is_cached_for_an_hour_unless_something_failed_on_the_way():
    svc = SimpleNamespace(CACHE_TTL=3600)
    st = SimilarState(req=resolve_request(1))
    assert hooks.cache_ttl(svc, st) == 3600  # a state that never met a layer
    st.layer_run = SimpleNamespace(degraded=False)
    assert hooks.cache_ttl(svc, st) == 3600
    st.layer_run = SimpleNamespace(degraded=True)
    assert hooks.cache_ttl(svc, st) == hooks.DEGRADED_CACHE_TTL == 60
    st = SimilarState(req=resolve_request(1))
    st.mark_degraded("a channel failed")
    assert hooks.cache_ttl(svc, st) == 60


# --- through the pipeline -------------------------------------------------------------


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


class Memory:
    """A cache that keeps what it was given, and for how long."""

    def __init__(self) -> None:
        self.data: dict = {}
        self.ttl: dict = {}

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ttl=None):
        self.data[key] = value
        self.ttl[key] = ttl


class Ttls:
    """A cache that stores nothing and remembers every TTL it was asked for."""

    def __init__(self) -> None:
        self.seen: list = []

    async def get(self, key):
        return None

    async def set(self, key, value, ttl=None):
        self.seen.append(ttl)


def plain_key() -> str:
    """The key the engine builds for the harness's call, layers aside."""
    return build_cache_key(pipeline_harness.Svc(None),
                           resolve_request(27205, limit=20, layers=reg.LayerRegistry.EMPTY))


async def test_without_layers_the_key_is_what_it_always_was(pipeline_run):
    cache = Memory()
    await pipeline_run(cache)
    assert list(cache.data) == [plain_key()]


async def test_a_layer_adds_its_part_and_nothing_else_moves(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    registry = await pipeline_harness.enable_layers(monkeypatch, Tokened("build-1"))
    cache = Memory()
    with_layer = await pipeline_run(cache)

    (key,) = cache.data
    assert key == plain_key() + ":ly=" + registry.tokens._last[1]
    assert [(r["tmdb_id"], r["score"]) for r in with_layer] == [(r["tmdb_id"], r["score"])
                                                               for r in plain]


async def test_a_rebuilt_layer_empties_the_cache_of_its_results_on_its_own(
        pipeline_run, monkeypatch):
    layer = Tokened("build-1")
    registry = await pipeline_harness.enable_layers(monkeypatch, layer)
    now, clock = clock_at(0.0)
    monkeypatch.setattr(registry.tokens, "_clock", clock)
    cache = Memory()

    await pipeline_run(cache)
    (first_key,) = cache.data
    metrics.reset()
    await pipeline_run(cache)  # the same minute: served
    assert list(metrics.snapshot()["stages"]) == HIT and layer.reads == 1

    layer.token = "build-2"  # a build finished in between
    now[0] = tokens.REFRESH_S + 1
    metrics.reset()
    await pipeline_run(cache)

    second_key = plain_key() + ":ly=" + registry.tokens._last[1]
    assert set(cache.data) == {first_key, second_key}
    assert second_key[-12:] != first_key[-12:] and layer.reads == 2
    assert list(metrics.snapshot()["stages"]) == COMPUTE  # recomputed, not served stale


async def refuse(ctx, keys):
    raise RuntimeError("relation does not exist")


async def test_a_list_that_lacks_a_layer_is_kept_a_minute_not_an_hour(pipeline_run, monkeypatch):
    await pipeline_harness.enable_layers(
        monkeypatch, Tokened("build-1", enrichers=(Enrich("e", hook=refuse),)))
    cache = Memory()
    await pipeline_run(cache)
    assert cache.ttl == {next(iter(cache.data)): hooks.DEGRADED_CACHE_TTL}

    await pipeline_harness.enable_layers(monkeypatch, Tokened("build-1"))  # a healthy layer
    healthy = Memory()
    await pipeline_run(healthy)
    assert healthy.ttl == {next(iter(healthy.data)): service.RecommendationService.CACHE_TTL}


async def test_a_hook_the_engine_skipped_leaves_the_same_short_ttl(pipeline_run, monkeypatch):
    """A hook behind an open breaker never runs — and the list that lacks
    it is kept just as briefly."""
    enricher = Enrich("e", hook=refuse)
    await pipeline_harness.enable_layers(monkeypatch, Tokened("build-1", enrichers=(enricher,)))
    for _ in range(8):
        calls_before, cache = enricher.calls, Ttls()
        await pipeline_run(cache)
        if enricher.calls == calls_before:  # the breaker was open throughout
            assert cache.seen == [hooks.DEGRADED_CACHE_TTL]
            return
    pytest.fail("the breaker never opened")
