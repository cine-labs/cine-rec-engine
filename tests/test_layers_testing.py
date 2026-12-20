"""The contract kit (`cine_rec_engine/layers/testing.py`): a layer that
keeps the contract passes it — collected here, as a layer's own suite
would collect it — and each check says what a layer that breaks it did.

`cine-rec layers new` is in `test_layers_template.py`; the kit over a
real catalog, with a database, in the integration suite."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from cine_rec_engine.layers import Entity, FeatureSpec, LayerBase
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.config import LayerSettings
from cine_rec_engine.layers.testing import (
    ENV_REGEN,
    LayerContract,
    NoDatabase,
    a_context,
    check_budget,
    check_channels,
    check_enricher,
    check_golden,
    check_pre_cache_rerankers_see_no_user,
    check_providers,
    check_rerankers,
    check_well_formed,
    golden_vectors,
    key_of,
    result_rows,
    synthetic,
)
from cine_rec_engine.similar.resolve import resolve_request


class SameLanguage:
    """A provider that reads the titles themselves and what was enriched."""

    specs = (FeatureSpec("same_language", "same original language", 0.0),
             FeatureSpec("tagged", "carries the tag", 0.0))
    requires = frozenset({"whole.tag"})
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[self._same(seed, cand), float(cand.ext.get("whole", {}).get("tag", 0.0))]
                 for cand in cands] for seed in seeds]

    @staticmethod
    def _same(seed, cand) -> float:
        language = seed.info.get("original_language")
        return 1.0 if language and language == cand.info.get("original_language") else 0.0


class Tags:
    """An Enricher that needs nothing but the keys."""

    name = "tags"
    scope = "both"
    provides = frozenset({"tag"})

    async def enrich(self, ctx, keys):
        return {tuple(key): {"tag": 1.0} for key in keys}


class Nothing:
    """A channel that recalls nothing."""

    name = "nothing"
    order = 100
    gate_exempt = True
    max_per_seed = 60

    async def recall(self, ctx, seeds):
        return [[] for _ in seeds]


class ByScore:
    """A pre_cache Reranker that only sorts."""

    name = "by_score"
    stage = "pre_cache"
    order = 250
    replaces = None

    def rerank(self, ctx, rows):
        return sorted(rows, key=lambda row: -row["score"])


class Whole(LayerBase):
    """A layer with every part the kit knows how to look at."""

    name = "whole"
    version = "1.0.0"

    def features(self):
        return (SameLanguage(),)

    def enrichers(self):
        return (Tags(),)

    def channels(self):
        return (Nothing(),)

    def rerankers(self):
        return (ByScore(),)


class TestWholeLayer(LayerContract):
    """The kit, collected: every part of `Whole` is looked at."""

    layer = Whole
    budget_ms = 100.0  # a shared machine's timing; the engine's own is 10

    def test_the_kit_bound_every_part(self, bound):
        assert (len(bound.features), len(bound.enrichers), len(bound.channels),
                len(bound.rerankers)) == (1, 1, 1, 1)
        assert isinstance(bound.layer, Whole) and bound.name == "whole"

    def test_the_titles_are_seeds_and_candidates(self, titles):
        seeds, cands = titles
        assert (len(seeds), len(cands)) == (20, 150)
        assert {key_of(row) for row in seeds}.isdisjoint(key_of(row) for row in cands)

    def test_the_enrichment_reaches_the_providers(self, entities):
        _seeds, cands = entities
        assert cands[0].ext == {"whole": {"tag": 1.0}} and cands[0].key[1] in ("movie", "tv")

    def test_the_context_is_the_engines_shape(self, bound, context):
        assert context.pool is not None and context.config == {}
        assert context.request.user_id is None and context.deadline > 0

    def test_the_rerankers_are_handed_result_rows(self, rows):
        assert len(rows) == 30 and rows[0]["tmdb_id"] and "ext" in rows[0]


# --- what a layer that breaks the contract is told ---------------------------------


def bound_of(layer: Any, **settings: Any):
    check_well_formed(layer)
    return reg._bind(layer, "test", LayerSettings(**settings))


def entities(ext: dict | None = None):
    seeds, cands = synthetic(4, 6)

    def as_entities(rows):
        return [Entity(key=key_of(row), info=row, ext=dict(ext) if ext else {}) for row in rows]

    return as_entities(seeds), as_entities(cands)


def a_layer(**hooks: Any) -> Any:
    """A layer made of the hooks a test gives; "under_test" unless it
    says another name."""
    hooks.setdefault("name", "under_test")
    return type("UnderTest", (LayerBase,), {"version": "1.0.0", **hooks})()


class Provider:
    def __init__(self, answer, specs=(FeatureSpec("f", "a feature", 0.0),)) -> None:
        self._answer = answer
        self.specs = tuple(specs)
        self.requires = frozenset()
        self.needs_core_vector = False
        self.offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return self._answer(seeds, cands, pair)


def test_a_provider_that_keeps_the_contract_passes_and_its_vectors_are_returned():
    provider = Provider(lambda s, c, p: [[[0.5] for _ in c] for _ in s])
    seeds, cands = entities()

    vectors = check_providers(bound_of(a_layer(features=lambda self: (provider,))), seeds, cands)

    assert vectors == {"f": [[[0.5] * 1 for _ in range(6)] for _ in range(4)]}


def test_a_provider_in_another_shape_is_told_what_came_back():
    provider = Provider(lambda s, c, p: [[[0.5, 0.5] for _ in c] for _ in s])

    with pytest.raises(AssertionError, match=r"returned 2 values at \[0\]\[0\], expected 1"):
        check_providers(bound_of(a_layer(features=lambda self: (provider,))), *entities())


def test_a_provider_that_answers_differently_the_second_time_is_told():
    calls: list = []

    def counting(seeds, cands, pair):
        calls.append(1)
        return [[[float(len(calls) % 2)] for _ in cands] for _ in seeds]  # 1, then 0, then 1…

    provider = Provider(counting)

    with pytest.raises(AssertionError, match="another answer the second time"):
        check_providers(bound_of(a_layer(features=lambda self: (provider,))), *entities())


def test_a_value_outside_its_declared_range_is_told_before_the_engine_clips_it():
    provider = Provider(lambda s, c, p: [[[5.0] for _ in c] for _ in s])

    with pytest.raises(AssertionError, match="outside its declared range \\[-1, 1\\]"):
        check_providers(bound_of(a_layer(features=lambda self: (provider,))), *entities())


def test_an_error_a_provider_raises_is_its_own_not_the_kits():
    def blow(seeds, cands, pair):
        raise ValueError("model not loaded")

    with pytest.raises(ValueError, match="model not loaded"):
        layer = a_layer(features=lambda self: (Provider(blow),))
        check_providers(bound_of(layer), *entities())


def test_a_provider_past_its_budget_is_told_how_far():
    def slow(seeds, cands, pair):
        time.sleep(0.02)
        return [[[0.0] for _ in cands] for _ in seeds]

    with pytest.raises(AssertionError, match=r"takes [0-9.]+ ms over 4 seeds × 6 candidates;"
                                             " the budget is 5 ms"):
        layer = a_layer(features=lambda self: (Provider(slow),))
        check_budget(bound_of(layer), *entities(), budget_ms=5)


class Enricher:
    def __init__(self, answer) -> None:
        self._answer = answer
        self.name = "e"
        self.scope = "both"
        self.provides = frozenset({"x"})

    async def enrich(self, ctx, keys):
        return self._answer(keys)


async def test_an_enricher_that_answers_only_what_it_was_asked_passes():
    enricher = Enricher(lambda keys: {tuple(key): {"x": 1} for key in keys})
    bound = bound_of(Whole())

    data = await check_enricher(bound, enricher, a_context(bound, resolve_request([1])),
                                [{"id": 1, "media_type": "movie"}])

    assert data == {(1, "movie"): {"x": 1}}


async def test_an_enricher_that_answers_a_key_it_was_not_asked_is_told():
    enricher = Enricher(lambda keys: {tuple(keys[0]): {"x": 1}, (999, "movie"): {"x": 1}})
    bound = bound_of(Whole())

    with pytest.raises(AssertionError, match="not asked for: 999/movie"):
        await check_enricher(bound, enricher, a_context(bound, resolve_request([1])),
                             [{"id": 1, "media_type": "movie"}])


async def test_an_enricher_that_answers_something_else_than_a_mapping_is_told():
    enricher = Enricher(lambda keys: ["not", "a", "mapping"])
    bound = bound_of(Whole())

    with pytest.raises(AssertionError, match="enricher 'e': an Enricher must return a mapping"):
        await check_enricher(bound, enricher, a_context(bound, resolve_request([1])),
                             [{"id": 1, "media_type": "movie"}])


class Channel:
    name = "c"
    order = 100
    gate_exempt = True
    max_per_seed = 60

    def __init__(self, answer) -> None:
        self._answer = answer

    async def recall(self, ctx, seeds):
        return self._answer(seeds)


async def test_a_channel_that_returns_one_list_per_seed_passes_and_another_count_is_told():
    bound = bound_of(a_layer(channels=lambda self: (
        Channel(lambda seeds: [[(155, "movie"), [(1398, "tv"), 0.7]], []]),)))
    seeds = [{"id": 1, "media_type": "movie"}, {"id": 2, "media_type": "tv"}]
    context = a_context(bound, resolve_request([1, 2]))

    await check_channels(bound, context, seeds)

    (channel,) = bound.channels
    channel._answer = lambda seeds: [[]]  # one list for two seeds
    with pytest.raises(AssertionError, match="channel 'c': a recall channel must return one list"
                                             " per seed \\(2\\), got 1 lists"):
        await check_channels(bound, context, seeds)


class Reranker:
    name = "r"
    stage = "pre_cache"
    order = 250
    replaces = None

    def __init__(self, rerank) -> None:
        self._rerank = rerank

    def rerank(self, ctx, rows):
        return self._rerank(ctx, rows)


ROWS = [{"tmdb_id": 1, "media_type": "movie", "score": 3.0},
        {"tmdb_id": 2, "media_type": "movie", "score": 5.0}]


def test_a_reranker_that_adds_a_row_is_told():
    reranker = Reranker(lambda ctx, rows: rows + [{"tmdb_id": 3, "score": 9.0}])
    bound = bound_of(a_layer(rerankers=lambda self: (reranker,)))

    with pytest.raises(AssertionError, match="reranker 'r': a reranker returned tmdb_id 3"):
        check_rerankers(bound, a_context(bound, resolve_request([1])), ROWS)


def test_a_pre_cache_reranker_that_reads_the_user_is_told():
    def by_user(ctx, rows):
        return sorted(rows, key=lambda row: row["score"], reverse=bool(ctx.request.user_id))

    rerankers = lambda self: (Reranker(by_user),)  # noqa: E731 — one expression, twice
    sees_users = a_layer(name="sees_users", reads_user_data=True, rerankers=rerankers)
    with pytest.raises(AssertionError, match="gave another answer with a user on the request"):
        check_pre_cache_rerankers_see_no_user(bound_of(sees_users), ROWS, [{"id": 1}])

    # a layer that does not read user data is never shown one, whatever it does
    check_pre_cache_rerankers_see_no_user(
        bound_of(a_layer(name="blind", rerankers=rerankers)), ROWS, [{"id": 1}])


async def test_a_hook_that_reaches_for_a_database_there_is_none_is_told_so():
    bound = bound_of(Whole())
    context = a_context(bound, resolve_request([(1, "movie")]))

    with pytest.raises(NoDatabase, match="reached for the database and the run has none — set"
                                             " fixtures = 'demo'"):
        context.pool.acquire()
    with pytest.raises(NoDatabase):
        await context.fetch("SELECT 1")


# --- the golden file ----------------------------------------------------------------


def test_a_golden_file_is_written_once_and_compared_after(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_REGEN, raising=False)
    bound = bound_of(Whole())
    seeds, cands = entities()
    path = tmp_path / "golden_ext.json"

    with pytest.raises(AssertionError, match="golden_ext.json is missing"):
        check_golden(bound, seeds, cands, path)

    monkeypatch.setenv(ENV_REGEN, "1")
    check_golden(bound, seeds, cands, path)
    monkeypatch.delenv(ENV_REGEN)
    stored = json.loads(path.read_text())
    assert len(stored) == 3 * 5  # the first 3 seeds × 5 candidates, a {"vec": [...]} each
    assert [entry["vec"] for entry in stored] == [
        entry["vec"] for entry in golden_vectors(bound, seeds, cands)]

    check_golden(bound, seeds, cands, path)  # the same layer, the same vectors

    path.write_text(json.dumps([{"vec": [0.0, 0.0]}] * 15))
    with pytest.raises(AssertionError, match="not what golden_ext.json says"):
        check_golden(bound, seeds, cands, path)


# --- the titles and the rows --------------------------------------------------------


def test_synthetic_titles_are_shaped_like_the_engines_and_never_share_an_id():
    seeds, cands = synthetic()

    assert (len(seeds), len(cands)) == (20, 150)
    assert key_of(seeds[0]) == (1000, "movie") and key_of(cands[0]) == (1020, "movie")
    assert key_of(seeds[4]) == (1004, "tv")  # every fifth title is a series
    assert {row["id"] for row in seeds}.isdisjoint(row["id"] for row in cands)
    for field in ("genres", "original_language", "overview", "director_ids", "cast_ids"):
        assert all(field in row for row in seeds + cands)
    assert len(synthetic(2, 3)[1]) == 3


def test_result_rows_are_what_a_reranker_is_handed():
    _seeds, cands = synthetic(4, 6)

    rows = result_rows(*entities())

    first = cands[0]
    assert len(rows) == 6 and rows[0] == {
        "tmdb_id": first["id"], "media_type": first["media_type"], "score": 1.0,
        "title": first["title"], "genres": first["genres"], "rating": first["rating"],
        "ext": {}}
