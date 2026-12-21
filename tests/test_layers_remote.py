"""A layer that runs somewhere else (`cine_rec_engine/layers/remote.py`,
RFC §10): the manifest, what crosses the wire for each hook, the startup
check, and a remote layer in the pipeline — over a transport double, and
once over a real socket."""

from __future__ import annotations

import asyncio
import datetime
import inspect
import json
import threading
import time
from types import SimpleNamespace

import pytest

import pipeline_harness
from cine_rec_engine import metrics
from cine_rec_engine.layers import API_VERSION, Entity, LayerError, PairInputs
from cine_rec_engine.layers import hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers import remote
from cine_rec_engine.layers.remote import RemoteError, RemoteLayer, parse_manifest
from cine_rec_engine.layers.runtime import LayerValueError
from test_similar_pipeline import _NoCache

URL = "https://layers.example.com/mood/"

MANIFEST = {
    "name": "mood",
    "version": "1.2.0",
    "features": [{"specs": [{"name": "vibe", "label": "a mood match", "default_weight": 50.0}],
                  "requires": ["mood.vibe"], "info": ["genres"]}],
    "enrichers": [{"name": "mood", "scope": "both", "provides": ["vibe"]}],
    "channels": [{"name": "vibes", "gate_exempt": True}],
    "rerankers": [{"name": "calm", "stage": "post_cache", "order": 250}],
}
#: A layer that brings one feature and the Enricher it reads: what moves a score.
FEATURE_ONLY = {key: MANIFEST[key] for key in ("name", "version", "features", "enrichers")} | {
    "channels": [], "rerankers": []}


class Endpoint:
    """What an endpoint answers, and what it was asked: the transport double."""

    def __init__(self, manifest=MANIFEST) -> None:
        self.manifest = manifest
        self.status: dict = {}      # path → a status instead of success
        self.overrides: dict = {}   # path → (status, answer), or a function of the body giving it
        self.asked: list = []       # (method, path, body)
        self.cancelled = 0          # requests taken off the wire before they ended

    async def __call__(self, method, path, body):
        self.asked.append((method, path, body))
        if path in self.overrides:
            answer = self.overrides[path](body) if callable(self.overrides[path]) \
                else self.overrides[path]
            return await answer if inspect.isawaitable(answer) else answer
        status = self.status.get(path, 200)
        if status != 200:
            return status, None
        if path == "/manifest":
            return 200, self.manifest
        if path == "/token":
            return 200, {"token": "build-9"}
        if path == "/enrich":
            return 200, [{"vibe": [1.0, 0.0]} for _ in body["keys"]]
        if path == "/recall":
            return 200, [[] for _ in body["seeds"]]
        if path == "/features":
            return 200, [[[0.8] for _ in body["cands"]] for _ in body["seeds"]]
        if path == "/rerank":
            return 200, sorted(body["rows"], key=lambda row: -row["score"])
        return 404, None


A_DOUBLE = object()


@pytest.fixture
def links():
    """Every remote layer a test builds, closed after it: each holds a
    thread and a loop of its own. `endpoint=None` leaves the wire real."""
    opened: list = []

    def build(url=URL, manifest=MANIFEST, **options) -> tuple:
        # by default the wire's double, serving the manifest the layer is built from
        endpoint = options.pop("endpoint", A_DOUBLE)
        if endpoint is A_DOUBLE:
            endpoint = Endpoint(manifest)
        layer = RemoteLayer(url, manifest, transport=endpoint, **options)
        opened.append(layer)
        return layer, endpoint

    yield build
    for layer in opened:
        layer.close()


@pytest.fixture(autouse=True)
def quiet_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- the manifest -------------------------------------------------------------------


def test_the_manifest_is_kept_checked_and_complete():
    kept = parse_manifest(MANIFEST)

    assert (kept["name"], kept["version"], kept["api_version"]) == ("mood", "1.2.0", API_VERSION)
    assert kept["features"] == [{
        "specs": [{"name": "vibe", "label": "a mood match", "default_weight": 50.0,
                   "boring": False, "lo": -1.0, "hi": 1.0}],
        "requires": ("mood.vibe",), "info": ("genres",), "needs_core_vector": False}]
    assert kept["enrichers"] == [{"name": "mood", "scope": "both", "provides": ("vibe",)}]
    assert kept["channels"] == [{"name": "vibes", "order": 100, "gate_exempt": True,
                                 "max_per_seed": 60}]
    assert kept["rerankers"] == [{"name": "calm", "stage": "post_cache", "order": 250,
                                  "replaces": None}]


def test_a_manifest_may_come_from_a_file(tmp_path):
    path = tmp_path / "mood.json"
    path.write_text(json.dumps(MANIFEST))

    assert parse_manifest(str(path)) == parse_manifest(MANIFEST)
    assert parse_manifest(path) == parse_manifest(MANIFEST)
    with pytest.raises(LayerError, match="cannot be read"):
        parse_manifest(tmp_path / "nope.json")


@pytest.mark.parametrize("broken, message", [
    ([], "the manifest must be an object"),
    ({**MANIFEST, "extra": 1}, "unknown keys in the manifest"),
    ({**MANIFEST, "name": "Mood"}, "lower-case letters"),
    ({**MANIFEST, "version": " "}, "version must be a non-empty string"),
    ({**MANIFEST, "api_version": "1"}, "api_version"),
    ({**MANIFEST, "features": "none"}, "features must be a list"),
    ({**MANIFEST, "features": [{}]}, r"features\[0\].specs must hold at least one"),
    ({**MANIFEST, "features": [{"specs": [{"name": "vibe", "w": 1}]}]},
     r"unknown keys in features\[0\].specs\[0\]"),
    ({**MANIFEST, "features": [{"specs": [{"name": "vibe", "label": "x", "default_weight": 1}],
                               "requires": "vec"}]}, "must be a list of names"),
])
def test_a_manifest_that_is_not_one_is_refused(broken, message):
    with pytest.raises(LayerError, match=message):
        parse_manifest(broken)


def test_a_layer_cannot_be_built_without_the_manifest():
    with pytest.raises(LayerError, match="RemoteLayer.discover"):
        RemoteLayer(URL)


async def test_the_registry_takes_a_remote_layer_like_any_other(links):
    layer, endpoint = links()

    registry = await reg.build_registry(None, [layer])

    assert registry.names == ("mood",) and registry.problems == ()
    assert [len(getattr(registry, kind)) for kind in ("features", "enrichers", "channels",
                                                       "rerankers")] == [1, 1, 1, 1]
    assert endpoint.asked == [("GET", "/manifest", None)]  # setup asked what it serves


async def test_discover_builds_the_layer_from_what_the_endpoint_says():
    endpoint = Endpoint()

    layer = await RemoteLayer.discover(URL, transport=endpoint)
    try:
        assert (layer.name, layer.version) == ("mood", "1.2.0")
        assert len(layer.features()) == 1 and len(layer.rerankers()) == 1
        assert endpoint.asked == [("GET", "/manifest", None)]
    finally:
        layer.close()


def test_a_token_is_sent_as_a_bearer_and_the_headers_kept():
    assert remote._auth("s3cret", {"X-Tenant": "a"}) == {
        "X-Tenant": "a", "Authorization": "Bearer s3cret"}
    assert remote._auth(None, None) == {}


# --- what crosses the wire ----------------------------------------------------------


KEYS = [(27205, "movie"), (155, "movie"), (1399, "tv")]
SENT_KEYS = [[27205, "movie"], [155, "movie"], [1399, "tv"]]


async def test_an_enricher_sends_its_keys_and_gets_one_payload_per_key(links):
    layer, endpoint = links()
    (enricher,) = layer.enrichers()

    answer = await enricher.enrich(None, KEYS)

    assert (enricher.scope, enricher.provides) == ("both", frozenset({"vibe"}))
    assert endpoint.asked == [("POST", "/enrich", {"enricher": "mood", "keys": SENT_KEYS})]
    assert answer == {key: {"vibe": [1.0, 0.0]} for key in KEYS}


async def test_a_key_the_endpoint_has_nothing_for_is_left_out(links):
    layer, endpoint = links()
    endpoint.overrides["/enrich"] = (200, [None, {"vec": [1]}, None])

    answer = await layer.enrichers()[0].enrich(None, KEYS)

    assert answer == {(155, "movie"): {"vec": [1]}}


async def test_an_answer_that_does_not_match_the_keys_is_a_failure_of_shape(links):
    layer, endpoint = links()
    endpoint.overrides["/enrich"] = (200, [])

    with pytest.raises(LayerValueError, match="one payload or null per key"):
        await layer.enrichers()[0].enrich(None, KEYS)


async def test_a_channel_sends_the_seeds_and_its_rows_are_read_like_a_local_ones(links):
    layer, endpoint = links()
    endpoint.overrides["/recall"] = (200, [[[155, "movie", 0.9], [27205, "movie"]], []])

    rows = await layer.channels()[0].recall(None, KEYS[:2])

    assert endpoint.asked[-1] == ("POST", "/recall",
                                  {"channel": "vibes", "seeds": SENT_KEYS[:2]})
    assert hooks.as_recalled(rows, 2) == [
        [((155, "movie"), 0.9), ((27205, "movie"), None)], []]


@pytest.mark.parametrize("answer, message", [
    (None, "one list of rows per seed"),
    ("rows", "one list of rows per seed"),
    ([["x"]], r"got the row 'x', which is not \[tmdb_id, media_type, score\?\]"),
    ([[155, "movie", "high"]], "which is not"),
    ([None], "seed 0 got NoneType, not a list of rows"),
])
async def test_a_recall_answer_that_is_not_rows_is_a_failure_of_shape(links, answer, message):
    layer, endpoint = links()
    endpoint.overrides["/recall"] = (200, answer)

    with pytest.raises(LayerValueError, match=message):
        await layer.channels()[0].recall(None, KEYS[:1])


def a_provider(layer):
    """The layer's one provider as the engine binds it: with its slice of
    the extension vector."""
    return SimpleNamespace(bound=SimpleNamespace(name="mood"), provider=layer.features()[0],
                           offset=0, width=1)


async def test_a_provider_sends_what_it_declared_to_read_and_nothing_more(links):
    layer, endpoint = links()
    seeds = [Entity(key=(27205, "movie"), info={
        "genres": ["Action"], "overview": "A long text…", "release": datetime.date(2010, 7, 16),
        "votes": 24000}, ext={"mood": {"vec": [1.0]}})]
    cands = [Entity(key=(155, "movie"), info={"genres": ["Crime"]}, via="tmdb")]

    answer = await asyncio.to_thread(
        layer.features()[0].compute_batch, seeds, cands, PairInputs(overview_sim=[[0.25]]))

    assert endpoint.asked[-1] == ("POST", "/features", {
        "provider": 0,
        "seeds": [{"key": [27205, "movie"], "ext": {"mood": {"vec": [1.0]}}, "via": None,
                   "info": {"genres": ["Action"]}}],
        "cands": [{"key": [155, "movie"], "ext": {}, "via": "tmdb", "info": {"genres": ["Crime"]}}],
        "overview_sim": [[0.25]], "core_vectors": None})
    assert hooks.feature_matrix(answer, 1, 1, a_provider(layer)) == [[[0.8]]]


async def test_the_core_vectors_are_sent_when_the_provider_asked_for_them(links):
    manifest = {**FEATURE_ONLY, "features": [{
        "specs": [{"name": "vibe", "label": "a mood match", "default_weight": 1.0}],
        "needs_core_vector": True}]}
    layer, endpoint = links(manifest=manifest)
    vectors = [[[0.5] * 28]]

    await asyncio.to_thread(layer.features()[0].compute_batch,
                            [Entity(key=(27205, "movie"))], [Entity(key=(155, "movie"))],
                            PairInputs(overview_sim=[[0.0]], core_vectors=vectors))

    body = endpoint.asked[-1][2]
    assert body["core_vectors"] == vectors and body["seeds"][0]["info"] == {}
    assert body["seeds"] == [{"key": [27205, "movie"], "ext": {}, "via": None, "info": {}}]


def test_a_reranker_sends_json_rows_and_gets_them_back_over_their_own(links):
    layer, endpoint = links()
    (reranker,) = layer.rerankers()
    buffer = memoryview(b"x")
    rows = [{"tmdb_id": 155, "score": 3.0, "media_type": "movie", "genres": ["Crime"],
             "buffer": buffer},
            {"tmdb_id": 27205, "score": 5.0, "media_type": "movie", "genres": ["Action"]}]

    back = reranker.rerank(None, rows)

    assert reranker.offload and (reranker.stage, reranker.order) == ("post_cache", 250)
    assert endpoint.asked[-1][2] == {
        "reranker": "calm",
        "rows": [{"tmdb_id": 155, "score": 3.0, "media_type": "movie", "genres": ["Crime"]},
                 {"tmdb_id": 27205, "score": 5.0, "media_type": "movie",
                  "genres": ["Action"]}]}
    assert [row["tmdb_id"] for row in back] == [27205, 155]
    assert back[1]["buffer"] == buffer  # what could not cross the wire is still on the row


def test_a_movie_and_a_series_sharing_an_id_come_back_over_their_own_rows(links):
    layer, _endpoint = links()
    (reranker,) = layer.rerankers()
    film, series = memoryview(b"m"), memoryview(b"t")
    rows = [{"tmdb_id": 42, "score": 1.0, "media_type": "movie", "buffer": film},
            {"tmdb_id": 42, "score": 2.0, "media_type": "tv", "buffer": series}]

    back = reranker.rerank(None, rows)

    assert [(row["media_type"], row["buffer"]) for row in back] == [
        ("tv", series), ("movie", film)]


async def test_a_status_that_is_not_success_fails_the_call(links):
    layer, endpoint = links()
    endpoint.status["/enrich"] = 503

    with pytest.raises(RemoteError, match=r"POST /enrich: HTTP 503") as failed:
        await layer.enrichers()[0].enrich(None, KEYS)

    assert failed.value.status == 503


async def test_the_token_is_what_the_endpoint_gives_and_nothing_is_an_empty_one(links):
    layer, endpoint = links()

    assert await layer.cache_token(None) == "build-9"
    endpoint.status["/token"] = 404
    assert await layer.cache_token(None) == ""
    endpoint.status.clear()
    endpoint.overrides["/token"] = (200, "build-10")
    assert await layer.cache_token(None) == "build-10"
    endpoint.overrides["/token"] = (200, {"token": None})
    assert await layer.cache_token(None) == ""


# --- the startup check --------------------------------------------------------------


async def test_an_endpoint_serving_another_layer_fails_the_layer(links):
    layer, endpoint = links()
    endpoint.manifest = {**MANIFEST, "version": "1.3.0"}

    with pytest.raises(RuntimeError, match="serves a different layer in version"):
        await layer.setup(None, {})


async def test_an_endpoint_that_cannot_be_asked_does_not_fail_the_layer(links):
    layer, endpoint = links()
    endpoint.status["/manifest"] = 503

    registry = await reg.build_registry(None, [layer])

    assert registry.names == ("mood",) and registry.problems == ()


async def test_an_endpoint_that_answers_something_else_than_a_manifest_fails_the_layer(links):
    layer, endpoint = links()
    endpoint.overrides["/manifest"] = (200, {"name": "mood"})

    with pytest.raises(LayerError, match="version must be a non-empty string"):
        await layer.setup(None, {})


async def test_told_not_to_verify_the_layer_never_asks(links):
    layer, endpoint = links(verify=False)

    await layer.setup(None, {})

    assert endpoint.asked == []


# --- in the pipeline -----------------------------------------------------------------


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


async def enable(monkeypatch, layer):
    registry = await reg.build_registry(None, [layer])
    monkeypatch.setattr(pipeline_harness.Svc, "layers", registry)
    return registry


async def test_a_remote_feature_moves_every_score_by_exactly_its_weight(pipeline_run, monkeypatch,
                                                                       links, tmp_path):
    config = tmp_path / "layers.json"
    config.write_text(json.dumps({"mood": {"timeout_ms": 500}}))  # room for the wire
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(config))
    plain = await pipeline_run(_NoCache())
    layer, endpoint = links(manifest=FEATURE_ONLY)
    await enable(monkeypatch, layer)

    shifted = await pipeline_run(_NoCache())

    by_id = {row["tmdb_id"]: row["score"] for row in shifted}
    common = [row for row in plain if row["tmdb_id"] in by_id]
    assert common
    for row in common:  # + 50 × 0.8 per seed, so as much on the weighted average
        assert by_id[row["tmdb_id"]] == pytest.approx(row["score"] + 40.0, rel=1e-9)
    paths = [path for _method, path, _body in endpoint.asked]
    assert paths[0] == "/manifest" and paths.count("/enrich") == 2 and paths[-1] == "/features"
    sent = endpoint.asked[-1][2]["cands"]
    assert len(sent) >= len(plain)  # the whole pool, before the cut
    assert all(set(cand["info"]) == {"genres"} for cand in sent)  # and of each title, only that


async def test_an_endpoint_that_fails_costs_the_layer_its_call_and_nothing_else(
        pipeline_run, monkeypatch, links):
    plain = await pipeline_run(_NoCache())
    layer, endpoint = links(manifest=FEATURE_ONLY)
    endpoint.status["/enrich"] = 500
    await enable(monkeypatch, layer)

    same = await pipeline_run(_NoCache())

    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    # asked for the seeds and for the candidates, refused both times
    assert metrics.snapshot()["layers"]["mood"]["enricher:mood"]["error"] == 2
    assert "/features" not in [path for _method, path, _body in endpoint.asked]


async def test_a_slow_endpoint_is_given_up_on_and_its_requests_taken_off_the_wire(
        pipeline_run, monkeypatch, links):
    async def hang(body):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            endpoint.cancelled += 1
            raise

    layer, endpoint = links(manifest=FEATURE_ONLY)
    endpoint.overrides["/enrich"] = hang
    await enable(monkeypatch, layer)

    started = time.perf_counter()
    rows = await pipeline_run(_NoCache())

    assert rows and time.perf_counter() - started < 10
    outcomes = metrics.snapshot()["layers"]["mood"]["enricher:mood"]
    assert outcomes["timeout"] + outcomes["budget"] == 2 and outcomes["ok"] == 0
    await asyncio.sleep(0.05)
    assert endpoint.cancelled >= 1  # the budget gave up on it, and the wire let go too


# --- over a real socket --------------------------------------------------------------


async def a_server():
    """An endpoint on this machine, serving the wire the module documents."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def manifest(_request):
        return web.json_response(MANIFEST)

    async def token(_request):
        return web.json_response({"token": "build-9"})

    async def enrich(request):
        body = await request.json()
        return web.json_response([{"vibe": [1.0]} for _ in body["keys"]])

    async def slow(_request):
        await asyncio.sleep(1.0)
        return web.json_response([])

    async def not_json(_request):
        return web.Response(text="<html>")

    app = web.Application()
    for path, handler in (("/manifest", manifest), ("/token", token), ("/enrich", enrich),
                          ("/slow", slow), ("/rerank", not_json)):
        app.router.add_get(path, handler)
        app.router.add_post(path, handler)
    server = TestServer(app)
    await server.start_server()
    return server


def link_threads():
    return [thread for thread in threading.enumerate()
            if thread.name.startswith("cine-rec-layer ")]


async def test_over_a_real_socket(links):
    server = await a_server()
    base = str(server.make_url("/")).rstrip("/") + "/"
    layer, _ = links(base, endpoint=None, token="s3cret")
    (enricher,) = layer.enrichers()
    (reranker,) = layer.rerankers()
    try:
        await layer.setup(None, {})  # the manifest checks out over the wire
        assert await layer.cache_token(None) == "build-9"
        assert await enricher.enrich(None, [(155, "movie")]) == {(155, "movie"): {"vibe": [1.0]}}
        with pytest.raises(LayerValueError, match="not JSON"):  # from a worker thread, as the
            await asyncio.to_thread(  # engine runs it: the loop that serves stays free
                reranker.rerank, None, [{"tmdb_id": 155, "score": 1.0}])
    finally:
        await server.close()


async def test_a_request_the_endpoint_does_not_answer_in_time_ends_on_the_wire(links):
    server = await a_server()
    base = str(server.make_url("/")).rstrip("/") + "/"
    layer, _ = links(base, endpoint=None, timeout_ms=100)
    try:
        await layer.setup(None, {})
        endpoint = layer.enrichers()[0]
        with pytest.raises(RemoteError, match="no answer in time"):
            await endpoint._link.call("POST", "/slow", {})
    finally:
        await server.close()


async def test_close_shuts_the_link_and_the_layer_can_open_it_again(links):
    layer, _ = links()
    await layer.cache_token(None)
    assert len(link_threads()) == 1

    layer.close()
    layer.close()  # twice is once

    await asyncio.sleep(0.05)
    assert link_threads() == []
    assert await layer.cache_token(None) == "build-9"  # opened again on demand
    assert len(link_threads()) == 1
