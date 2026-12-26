"""The embedding spaces of layers (`cine_rec_engine/layers/spaces.py`):
how one is bound and selected, what startup says about it, and the two
queries a space on a layer's own table answers.

No database here: the pool is a double that answers by SQL text. The SQL
itself runs against a real pgvector in
tests/integration/test_layers_spaces.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from loguru import logger

import pipeline_harness
from cine_rec_engine import metrics, service, tables
from cine_rec_engine.layers import EmbeddingSpace, hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers import spaces
from cine_rec_engine.model_spaces import REC_MODELS
from cine_rec_engine.similar import enrich as stage_six
from cine_rec_engine.similar.recall import CORE_CHANNELS, assemble_pool, recall_pool
from cine_rec_engine.similar.resolve import build_cache_key, resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import StubLayer
from test_find_similar_snapshot import _patch_everywhere
from test_similar_pipeline import _NoCache

LAYER = "crew_layer"
OWN = "vectors"            # the layer's own table, by its local name
OWN_TABLE = "ext_crew_layer.vectors"


def space(key="crew", column="embedding_crew", table="tmdb_movies", **more) -> EmbeddingSpace:
    return EmbeddingSpace(key, column, table=table, **more)


def own(key="v", column="embedding_v", table=OWN, **more) -> EmbeddingSpace:
    return EmbeddingSpace(key, column, table=table, **more)


async def registry_with(*declared, pool=None) -> reg.LayerRegistry:
    return await reg.build_registry(pool, [StubLayer(LAYER, spaces=declared)])


def own_tables(monkeypatch, **mapping):
    """Resolve the layer's own tables. A layer registers them with the
    engine in the storage step; until then this stands in for it."""
    real = tables.name

    def name(logical):
        return mapping.get(logical) or real(logical)

    monkeypatch.setattr(tables, "name", name)


def own_space(monkeypatch, **more) -> spaces.BoundSpace:
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    return spaces.BoundSpace.bind(StubLayer(LAYER), own(**more))


class FakePool:
    """Answers by a fragment of the SQL, and remembers what it was asked."""

    def __init__(self, *answers, broken=None):
        self.answers = answers          # (fragment, rows or a function of the args)
        self.broken = broken            # an exception to raise instead
        self.asked = []                 # (sql, args)

    def acquire(self):
        pool = self

        class Conn:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return None

            async def fetch(self, sql, *args):
                pool.asked.append((" ".join(sql.split()), args))
                if pool.broken is not None:
                    raise pool.broken
                for fragment, rows in pool.answers:
                    if fragment in sql:
                        return rows(args) if callable(rows) else rows
                raise AssertionError(f"unexpected query: {sql[:90]}")

        return Conn()


def column_row(present=True, typ="vector(384)", has_operator=True) -> dict:
    return {"present": present, "has_operator": has_operator, "typ": typ}


def catalog_row(i, media_type="movie", rating=8.0, votes=3000) -> dict:
    return {"id": i, "media_type": media_type, "title": f"Title {i}", "title_en": f"Title {i}",
            "overview": "a story", "overview_en": "a story", "genres": ["Crime"],
            "vote_average": rating, "vote_count": votes, "popularity": 10.0,
            "poster_path": None, "collection_id": None, "release_year": 2001}


def state_for(req, seeds=((1, "movie"),), cands=()) -> SimilarState:
    return SimilarState(
        req=req,
        seed_infos=[{"id": i, "media_type": m, "genres": ["Crime"]} for i, m in seeds],
        candidates=[catalog_row(i, m) for i, m in cands],
        enriched={},
    )


async def nothing(*_args, **_kwargs):
    return []


@pytest.fixture()
def logs():
    messages = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler)


@pytest.fixture(autouse=True)
def fresh_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- binding -----------------------------------------------------------------------


async def test_a_space_on_the_catalog_is_the_column_alone():
    (bound_space,) = (await registry_with(space())).spaces
    assert (bound_space.name, bound_space.column) == (f"{LAYER}.crew", "embedding_crew")
    assert bound_space.on_catalog and bound_space.table is None
    assert bound_space.key_columns == ("id", "media_type")
    assert bound_space.available and bound_space.dim is None  # no database asked yet
    assert bound_space.bound.name == LAYER and bound_space.space.column == "embedding_crew"


@pytest.mark.parametrize("table", ["tmdb_media", "tmdb_movies", "tmdb_tv"])
async def test_every_catalog_table_counts_as_the_catalog(table):
    assert (await registry_with(space(table=table))).spaces[0].on_catalog


async def test_a_space_on_the_layers_own_table_is_resolved_under_the_layers_name(monkeypatch):
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    bound_space = (await registry_with(own())).spaces[0]
    assert bound_space.name == f"{LAYER}.v" and not bound_space.on_catalog
    assert bound_space.table == OWN_TABLE and bound_space.available


async def test_a_local_name_that_is_registered_on_its_own_is_taken_as_it_is(monkeypatch):
    own_tables(monkeypatch, **{OWN: "somewhere.vectors"})
    assert (await registry_with(own())).spaces[0].table == "somewhere.vectors"


async def test_a_table_nothing_registered_switches_the_space_off():
    bound_space = (await registry_with(own(table="nowhere"))).spaces[0]
    assert not bound_space.available and bound_space.table is None
    assert bound_space.problem == "table 'nowhere' is not a registered table"


@pytest.mark.parametrize("declared, problem", [
    ({"column": "embedding v"}, "column 'embedding v' is not a lower-case identifier"),
    ({"column": "x; DROP TABLE tmdb_media"}, "is not a lower-case identifier"),
    ({"key_columns": ("id",)}, "key_columns ('id',) must be two lower-case column names"),
    ({"key_columns": ("id", "media type")}, "must be two lower-case column names"),
])
def test_a_name_that_cannot_enter_a_statement_switches_the_space_off(declared, problem):
    # The registry refuses such a layer first; `bind` is the second line,
    # for a space that reaches it another way.
    declared_space = EmbeddingSpace(**{"key": "crew", "column": "embedding_crew",
                                       "table": "tmdb_movies", **declared})
    bound_space = spaces.BoundSpace.bind(StubLayer(LAYER), declared_space)
    assert not bound_space.available and problem in bound_space.problem
    assert "must be" in " ".join(reg.layer_problems(StubLayer(LAYER, spaces=(declared_space,))))


async def test_two_spaces_of_one_layer_may_not_share_a_key():
    assert reg.layer_problems(StubLayer(LAYER, spaces=(space(), space()))) == [
        "spaces()['crew']: declared twice in this layer"]


# --- selection ----------------------------------------------------------------------


async def test_a_request_selects_a_layer_space_by_its_full_name():
    registry = await registry_with(space(cosine_weight=7.0))
    req = resolve_request([155], rec_model=f"{LAYER}.crew", layers=registry)
    assert req.model_key == f"{LAYER}.crew" and req.emb_column == "embedding_crew"
    assert req.score_weights == {**service.ACTIVE_WEIGHTS, "cosine_sim": 7.0}
    assert req.emb_space is registry.spaces[0]


async def test_a_weight_of_none_leaves_the_cosine_unscored():
    req = resolve_request([155], rec_model=f"{LAYER}.crew",
                          layers=await registry_with(space(cosine_weight=None)))
    assert req.emb_column == "embedding_crew"  # recall still runs in the space
    assert req.score_weights["cosine_sim"] == 0.0


async def test_without_a_weight_the_cosine_counts_what_a_registered_models_does():
    req = resolve_request([155], rec_model=f"{LAYER}.crew", layers=await registry_with(space()))
    assert req.score_weights["cosine_sim"] == REC_MODELS["minilm"]["cosine_weight"] == 10.0


async def test_a_space_that_startup_switched_off_is_not_selected():
    off = spaces.BoundSpace.bind(StubLayer(LAYER), own(table="nowhere"))
    bound = reg._bind(StubLayer(LAYER), "code", reg.LayerSettings())
    registry = reg.LayerRegistry(layers=(bound,))
    registry.spaces = (off,)
    assert registry.space_for(f"{LAYER}.v") is None
    req = resolve_request([155], rec_model=f"{LAYER}.v", layers=registry)
    assert (req.model_key, req.emb_column, req.score_weights, req.emb_space) == (
        None, None, None, None)


async def test_a_registered_model_wins_and_an_unknown_name_is_the_default():
    registry = await registry_with(space(key="minilm", column="embedding_other"))
    model = resolve_request([155], rec_model="minilm", layers=registry)
    assert model.emb_column == "embedding_minilm" and model.emb_space is None
    unknown = resolve_request([155], rec_model="no_layer.no_space", layers=registry)
    assert (unknown.model_key, unknown.emb_column, unknown.emb_space) == (None, None, None)
    bare = resolve_request([155], rec_model=f"{LAYER}.crew")  # no registry: as before
    assert (bare.model_key, bare.emb_column) == (None, None)


async def test_the_cache_tells_a_layer_space_from_the_default():
    registry = await registry_with(space())
    svc = SimpleNamespace(CACHE_PREFIX="cre")
    in_space = resolve_request([155], rec_model=f"{LAYER}.crew", layers=registry)
    plain = resolve_request([155], layers=registry)
    key = build_cache_key(svc, in_space)
    assert key != build_cache_key(svc, plain) and f":m={LAYER}.crew" in key


async def test_the_http_layer_takes_a_layer_space_where_find_similar_does():
    from cine_rec_engine.serve import _validate_model

    svc = SimpleNamespace(layers=await registry_with(space()))
    name = f"{LAYER}.crew"
    assert _validate_model(name, svc, layer_spaces=True) == name
    assert _validate_model("minilm", svc, layer_spaces=True) == "minilm"
    # The user row builds its vector from the catalog's own columns: not there
    with pytest.raises(HTTPException) as caught:
        _validate_model(name, svc)
    assert "/v1/similar takes it, this endpoint does not" in caught.value.detail
    with pytest.raises(HTTPException) as caught:
        _validate_model("nope", svc, layer_spaces=True)
    assert "<layer>.<key>" in caught.value.detail
    # And with no service to ask, as before
    assert _validate_model("minilm") == "minilm" and _validate_model(None) is None
    with pytest.raises(HTTPException):
        _validate_model(name)


# --- what startup says ---------------------------------------------------------------


async def test_startup_reads_the_column_of_both_fact_tables_for_a_catalog_space():
    pool = FakePool(("to_regclass", [column_row()]))
    bound_space = (await registry_with(space(dim=384), pool=pool)).spaces[0]
    assert bound_space.available and bound_space.dim == 384
    assert [args[0] for _, args in pool.asked] == ["tmdb_movies", "tmdb_tv"]
    assert all(args[1] == "embedding_crew" for _, args in pool.asked)


async def test_a_space_on_the_layers_own_table_is_read_there(monkeypatch):
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    pool = FakePool(("to_regclass", [column_row(typ="vector(4)")]))
    bound_space = (await registry_with(own(), pool=pool)).spaces[0]
    assert bound_space.available and bound_space.dim == 4
    assert [args[0] for _, args in pool.asked] == [OWN_TABLE]


@pytest.mark.parametrize("answer, problem", [
    (column_row(present=False), "table tmdb_movies does not exist"),
    (column_row(typ=None), "embedding_crew is missing on tmdb_movies, not a vector column"),
    (column_row(typ="real[]"), "embedding_crew is real[] on tmdb_movies, not a vector column"),
    (column_row(has_operator=False),
     "pgvector is not installed: the database has no <=> for vector"),
])
async def test_what_switches_a_space_off(answer, problem):
    pool = FakePool(("to_regclass", [answer]))
    bound_space = (await registry_with(space(), pool=pool)).spaces[0]
    assert not bound_space.available and bound_space.problem == problem


async def test_a_catalog_space_needs_the_column_on_both_fact_tables():
    pool = FakePool(("to_regclass", lambda args: [column_row(present=args[0] == "tmdb_movies")]))
    assert (await registry_with(space(), pool=pool)).spaces[0].problem == (
        "table tmdb_tv does not exist")


async def test_two_dimensions_on_the_catalog_switch_the_space_off():
    pool = FakePool(("to_regclass",
                     lambda args: [column_row(typ="vector(384)" if args[0] == "tmdb_movies"
                                              else "vector(768)")]))
    assert (await registry_with(space(), pool=pool)).spaces[0].problem == (
        "embedding_crew holds 384-dimensional vectors on tmdb_movies and 768 on tmdb_tv")


async def test_a_declared_dimension_has_to_match():
    right = FakePool(("to_regclass", [column_row(typ="vector(384)")]))
    assert (await registry_with(space(dim=384), pool=right)).spaces[0].dim == 384
    wrong = FakePool(("to_regclass", [column_row(typ="vector(384)")]))
    assert (await registry_with(space(dim=768), pool=wrong)).spaces[0].problem == (
        "embedding_crew holds 384-dimensional vectors; the space declares 768")


async def test_a_check_that_cannot_run_switches_the_space_off_never_the_layer(logs):
    pool = FakePool(broken=ConnectionError("relation lookups refused"))
    registry = await registry_with(space(), pool=pool)
    assert [b.name for b in registry.layers] == [LAYER]  # the layer loaded all the same
    assert registry.problems == ()
    assert registry.spaces[0].problem.startswith(
        "embedding_crew cannot be read on tmdb_movies: ConnectionError")
    assert any(f"space {LAYER}.crew is off" in m for m in logs)


async def test_a_space_that_never_reached_a_database_is_left_as_declared():
    bound_space = (await registry_with(space())).spaces[0]  # no pool: nothing asked
    assert bound_space.available and bound_space.dim is None


# --- the two queries of a space on the layer's own table ---------------------------


async def test_knn_reads_the_layers_table_and_takes_its_rows_from_the_catalog(monkeypatch):
    bound_space = own_space(monkeypatch)
    pool = FakePool(("WITH seed", [
        {"id": 3, "media_type": "movie", "knn_similarity": 0.9},
        {"id": 1, "media_type": "movie", "knn_similarity": 0.8},
        {"id": 2, "media_type": "tv", "knn_similarity": 0.7},
        {"id": 1, "media_type": "tv", "knn_similarity": 0.6},
        {"id": 5, "media_type": "movie", "knn_similarity": 0.0},  # a tie, as the query
        {"id": 4, "media_type": "movie", "knn_similarity": 0.0},  # ranked it
    ]))
    asked = []

    async def hydrate(_pool, keys):
        asked.append(list(keys))
        return [catalog_row(4), catalog_row(3), catalog_row(1), catalog_row(5),
                catalog_row(2, "tv", votes=3), catalog_row(1, "tv", rating=4.0)]

    monkeypatch.setattr("cine_rec_engine.queries.hydrate_candidates", hydrate)
    rows = await spaces.knn(pool, bound_space, seed_id=1, seed_media="movie", limit=10)

    sql, args = pool.asked[0]
    assert "FROM ext_crew_layer.vectors" in sql and "c.embedding_v <=> (SELECT v FROM seed)" in sql
    assert "IS NOT NULL AND c.media_type = $2" in sql         # the seed's own medium only
    assert "AND NOT (c.id = $1 AND c.media_type = $2)" in sql  # the seed itself, there only
    assert args == (1, "movie", 30)  # three times the limit, for the floors
    assert asked == [[(3, "movie"), (1, "movie"), (2, "tv"), (1, "tv"), (5, "movie"),
                     (4, "movie")]]  # one hydration
    assert [(r["id"], r["via"], r["knn_similarity"]) for r in rows] == [
        (3, "knn", 0.9), (1, "knn", 0.8), (5, "knn", 0.0), (4, "knn", 0.0)]
    # The query's own order throughout, the tie included. Gone: the tv row
    # under the vote floor, and the one under the rating floor.


async def test_cross_media_reads_both_media_and_the_limit_cuts(monkeypatch):
    bound_space = own_space(monkeypatch)
    pool = FakePool(("WITH seed", [
        {"id": i, "media_type": "movie", "knn_similarity": 1 - i / 100} for i in range(1, 8)]))

    async def hydrate(_pool, keys):
        return [catalog_row(k[0]) for k in keys]

    monkeypatch.setattr("cine_rec_engine.queries.hydrate_candidates", hydrate)
    rows = await spaces.knn(pool, bound_space, 1, "movie", limit=3, allow_cross_media=True,
                            vote_floor=100)
    assert "IS NOT NULL AND c.media_type = $2" not in pool.asked[0][0]  # both media
    assert pool.asked[0][1] == (1, "movie", 9)
    assert [r["id"] for r in rows] == [1, 2, 3]


async def test_a_seed_with_no_vector_in_the_space_recalls_nothing(monkeypatch):
    bound_space = own_space(monkeypatch)
    assert await spaces.knn(FakePool(("WITH seed", [])), bound_space, 1, "movie", limit=10) == []


async def test_pair_similarity_is_one_query_over_seeds_and_candidates(monkeypatch):
    bound_space = own_space(monkeypatch)
    pool = FakePool(("WITH s AS", [
        dict(zip(("seed_id", "seed_type", "cand_id", "cand_type", "sim"), row)) for row in (
            (1, "movie", 10, "movie", 0.8), (1, "movie", 11, "movie", 0.3),
            (2, "tv", 10, "tv", 0.5))]))
    got = await spaces.pair_similarity(
        pool, bound_space, [(1, "movie"), (2, "tv")], [(10, "movie"), (11, "movie"), (10, "tv")])

    sql, args = pool.asked[0]
    assert sql.count("FROM ext_crew_layer.vectors") == 2
    assert "(s.v <=> c.v)" in sql and "s.v IS NOT NULL AND c.v IS NOT NULL" in sql
    assert args == ([1, 2], ["movie", "tv"], [10, 11, 10], ["movie", "movie", "tv"])
    assert got == {(1, "movie"): {(10, "movie"): 0.8, (11, "movie"): 0.3},
                   (2, "tv"): {(10, "tv"): 0.5}}


async def test_nothing_to_compare_means_no_query(monkeypatch):
    pool = FakePool()
    bound_space = own_space(monkeypatch)
    assert await spaces.pair_similarity(pool, bound_space, [], [(1, "movie")]) == {}
    assert await spaces.pair_similarity(pool, bound_space, [(1, "movie")], []) == {}
    assert pool.asked == []


# --- the hooks: when the engine's own queries step aside ---------------------------


@pytest.mark.parametrize("rec_model", [None, "minilm", f"{LAYER}.crew"])
async def test_with_the_engines_space_or_a_catalog_one_the_hooks_step_aside(rec_model):
    registry = await registry_with(space())
    req = resolve_request([1], rec_model=rec_model, layers=registry)
    st = state_for(req)
    assert await hooks.knn(SimpleNamespace(pool=None), st.seed_infos, req, 40) is None
    assert await hooks.pair_similarity(SimpleNamespace(pool=None), st) is None


async def test_a_layer_table_space_answers_the_knn_channel_per_seed(monkeypatch):
    own_space(monkeypatch)
    seen = []

    async def knn(pool, space, seed_id, seed_media, limit, allow_cross, vote_floor):
        seen.append((space.name, space.on_catalog, seed_id, seed_media, limit, allow_cross,
                 vote_floor))
        if seed_id == 2:
            raise RuntimeError("connection refused")
        return [dict(catalog_row(seed_id + 10), via="knn", knn_similarity=0.9)]

    monkeypatch.setattr(spaces, "knn", knn)
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    req = resolve_request([1, 2], rec_model=f"{LAYER}.v", layers=await registry_with(own()),
                          allow_cross_media=True)
    seeds = state_for(req, seeds=((1, "movie"), (2, "tv"))).seed_infos

    got = await hooks.knn(SimpleNamespace(pool=None), seeds, req, 40, 100)

    assert seen == [(f"{LAYER}.v", False, 1, "movie", 40, True, 100),
                    (f"{LAYER}.v", False, 2, "tv", 40, True, 100)]
    assert got[0][0]["via"] == "knn" and got[0][0]["knn_similarity"] == 0.9
    assert isinstance(got[1], RuntimeError)  # one seed's failure degrades that seed alone


async def test_a_failing_cosine_query_answers_nothing_and_raises_nothing(monkeypatch):
    async def broken(*_args):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(spaces, "pair_similarity", broken)
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    req = resolve_request([1], rec_model=f"{LAYER}.v", layers=await registry_with(own()))
    st = state_for(req, cands=((10, "movie"),))
    assert await hooks.pair_similarity(SimpleNamespace(pool=None), st) == {}


# --- through the engine's stages ----------------------------------------------------


async def test_the_similarity_a_knn_row_carries_is_harvested(monkeypatch):
    canned = dict(catalog_row(4242), via="knn", knn_similarity=0.95)

    async def knn(*_args, **_kwargs):
        return [dict(canned)]

    monkeypatch.setattr(spaces, "knn", knn)
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    req = resolve_request([1], rec_model=f"{LAYER}.v", layers=await registry_with(own()))
    st = state_for(req)

    async def no_rows(_svc, seeds, _req):  # the channel's shape: one list per seed
        return [[] for _ in seeds]

    for channel in CORE_CHANNELS:
        if channel.name != "KNN":
            monkeypatch.setattr(channel, "fetch", no_rows)
    await recall_pool(SimpleNamespace(pool=None), st)
    assemble_pool(st)
    assert st.channel_names[1] == "KNN" and st.channel_rows[1] == [[canned]]
    assert st.candidates == [canned]
    assert st.seed_sim_by_seed == {(1, "movie"): {(4242, "movie"): 0.95}}


async def test_enrich_pool_takes_the_layers_cosine_and_keeps_what_knn_harvested(monkeypatch):
    seen = []

    async def cosine(pool, space, seeds, cands):
        seen.append((seeds, cands))
        return {(1, "movie"): {(11, "movie"): 0.4, (4242, "movie"): 0.1}}

    async def refuse(*_args, **_kwargs):
        raise AssertionError("the engine's cosine query must not run for a layer's table")

    monkeypatch.setattr(spaces, "pair_similarity", cosine)
    monkeypatch.setattr(stage_six, "enrich_by_key", nothing)
    monkeypatch.setattr(stage_six, "semantic_similarity_by_key", refuse)
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    req = resolve_request([1], rec_model=f"{LAYER}.v", layers=await registry_with(own()))
    st = state_for(req, cands=((11, "movie"), (4242, "movie")))
    # what the KNN channel already knew
    st.seed_sim_by_seed = {(1, "movie"): {(4242, "movie"): 0.95}}

    await stage_six.enrich_pool(SimpleNamespace(pool=None), st)

    assert seen == [([(1, "movie")], [(11, "movie"), (4242, "movie")])]
    # the harvested value stands
    assert st.seed_sim_by_seed == {(1, "movie"): {(4242, "movie"): 0.95, (11, "movie"): 0.4}}


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


async def test_a_catalog_space_runs_through_the_engines_queries_like_a_registered_model(
        pipeline_run, monkeypatch):
    seen = {}

    async def knn(pool, seed_id, media_type, limit=40, allow_cross_media=False,
                  emb_column=None, vote_floor=None):
        seen.setdefault("knn", []).append(emb_column)
        return []

    async def cosine(pool, seed_ids, candidate_ids, columns=None, weights=None,
                     seed_vectors=None):
        seen.setdefault("cosine", []).append((tuple(columns or ()), tuple(weights or ())))
        return {}

    _patch_everywhere(monkeypatch, "semantic_similarity_by_key", cosine)
    monkeypatch.setattr("cine_rec_engine.similar.recall.generate_knn_candidates", knn)
    # The public reference space's own column, declared by a layer instead
    await pipeline_harness.enable_layers(monkeypatch, StubLayer(
        LAYER, spaces=(EmbeddingSpace("twin", "embedding_minilm", cosine_weight=10.0),)))

    registered = await pipeline_run(_NoCache(), rec_model="minilm")
    engine_calls = {kind: list(calls) for kind, calls in seen.items()}
    assert engine_calls == {"knn": ["embedding_minilm"],
                            "cosine": [(("embedding_minilm",), (1.0,))]}
    seen.clear()
    twin = await pipeline_run(_NoCache(), rec_model=f"{LAYER}.twin")

    assert seen == engine_calls  # the same two queries, by the same column
    assert [(r["tmdb_id"], r["score"]) for r in twin] == [(r["tmdb_id"], r["score"])
                                                         for r in registered]


async def test_a_layer_table_space_feeds_the_knn_channel_and_the_cosine(pipeline_run, monkeypatch):
    own_tables(monkeypatch, **{f"{LAYER}__{OWN}": OWN_TABLE})
    canned = dict(catalog_row(4242), via="knn", knn_similarity=0.95)
    asked = []

    async def knn(pool, space, seed_id, seed_media, limit, allow_cross, vote_floor):
        asked.append(space.name)
        return [dict(canned)]

    async def cosine(pool, space, seeds, cands):
        asked.append((space.name, seeds))
        return {seeds[0]: {(4242, "movie"): 0.5}}

    async def refuse(*_args, **_kwargs):
        raise AssertionError("the engine's own queries must not run for a layer's table")

    monkeypatch.setattr(spaces, "knn", knn)
    monkeypatch.setattr(spaces, "pair_similarity", cosine)
    monkeypatch.setattr("cine_rec_engine.similar.recall.generate_knn_candidates", refuse)
    _patch_everywhere(monkeypatch, "semantic_similarity_by_key", refuse)
    await pipeline_harness.enable_layers(monkeypatch, StubLayer(LAYER, spaces=(own(),)))

    rows = await pipeline_run(_NoCache(), rec_model=f"{LAYER}.v")

    assert asked[0] == f"{LAYER}.v"  # the KNN channel
    assert asked[1] == (f"{LAYER}.v", [(27205, "movie")])  # then the cosine
    assert 4242 in {r["tmdb_id"] for r in rows}
    assert metrics.snapshot()["channels"]["KNN"] == {"coverage": 1.0, "contributed": 1, "total": 1}
