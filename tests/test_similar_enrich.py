"""Stages 5 and 6 — the prefilter, and the enrichment with its order.

The order inside `enrich_pool` is load-bearing (see the module): the
recalled candidates are enriched and measured first, and the caller's
outside candidates join last. These tests pin that order along with the
rest of what the stage asks for."""

from __future__ import annotations

from cine_rec_engine.similar import enrich as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState


class _Svc:
    pool = object()


def _row(i, media_type="movie", **extra) -> dict:
    return {"id": i, "media_type": media_type, **extra}


def _state(candidates, seeds=(155,), **kwargs) -> SimilarState:
    return SimilarState(
        req=resolve_request(list(seeds), **kwargs),
        seed_infos=[{"id": i, "media_type": "movie", "genres": ["Crime"]} for i in seeds],
        candidates=list(candidates),
        seen_keys={(c["id"], c["media_type"]) for c in candidates},
        seed_sim_by_seed={(155, "movie"): {(1, "movie"): 0.9}},
    )


# --- the prefilter ----------------------------------------------------------


async def test_without_session_filters_only_the_floors_and_the_gate_run(monkeypatch):
    asked: list = []

    def optimize(candidates, all_genres, target_count):
        asked.append(([c["id"] for c in candidates], list(all_genres), target_count))
        return candidates[:2]

    monkeypatch.setattr(stage, "optimize_candidate_selection", optimize)
    st = _state([_row(1), _row(2), _row(3)])
    st.seed_infos.append({"id": 27205, "media_type": "movie", "genres": ["Sci-Fi"]})

    assert await stage.prefilter(_Svc(), st) is True

    assert asked == [([1, 2, 3], ["Crime", "Sci-Fi"], 150)]
    assert [c["id"] for c in st.candidates] == [1, 2]


async def test_session_filters_run_first_and_can_end_the_request(monkeypatch):
    asked: list = []

    async def filters(pool, candidates, session_filters):
        asked.append(dict(session_filters))
        return []

    def never(*_args, **_kwargs):
        raise AssertionError("the floors must not run after the filters emptied the pool")

    monkeypatch.setattr(stage, "apply_recall_filters", filters)
    monkeypatch.setattr(stage, "optimize_candidate_selection", never)
    st = _state([_row(1), _row(2)], filters={"year_min": 1990})

    assert await stage.prefilter(_Svc(), st) is False

    assert asked[0]["year_min"] == 1990
    assert st.candidates == []


async def test_the_survivors_of_the_filters_are_what_the_floors_see(monkeypatch):
    async def filters(pool, candidates, session_filters):
        return [c for c in candidates if c["id"] != 2]

    seen: list = []

    def optimize(candidates, all_genres, target_count):
        seen.extend(c["id"] for c in candidates)
        return candidates

    monkeypatch.setattr(stage, "apply_recall_filters", filters)
    monkeypatch.setattr(stage, "optimize_candidate_selection", optimize)
    st = _state([_row(1), _row(2), _row(3)], filters={"genre_ids": [28]})

    await stage.prefilter(_Svc(), st)

    assert seen == [1, 3]


# --- the enrichment ---------------------------------------------------------


def _fakes(monkeypatch, **overrides) -> list:
    """Both queries answer with something identifiable; each call is
    recorded."""
    calls: list = []

    async def enrich(pool, keys):
        calls.append(("enrich", list(keys)))
        return {key: {"director_ids": [key[0] * 100]} for key in keys}

    async def semantic(pool, seeds, candidates, columns=None, weights=None,
                       seed_vectors=None, given_seeds=None):
        calls.append(("semantic", list(seeds), list(candidates), columns, weights,
                      seed_vectors))
        return {}

    fakes = dict(enrich_by_key=enrich,
                 semantic_similarity_by_key=semantic)
    fakes.update(overrides)
    for name, fn in fakes.items():
        monkeypatch.setattr(stage, name, fn)
    return calls


async def test_the_recalled_candidates_are_enriched_then_measured(monkeypatch):
    calls = _fakes(monkeypatch)
    st = _state([_row(1), _row(2, "tv")], rec_model="minilm")

    await stage.enrich_pool(_Svc(), st)

    assert calls == [
        ("enrich", [(1, "movie"), (2, "tv")]),
        ("semantic", [(155, "movie")], [(1, "movie"), (2, "tv")], ["embedding_minilm"], [1.0],
         None),
    ]
    assert st.enriched == {(1, "movie"): {"director_ids": [100]},
                           (2, "tv"): {"director_ids": [200]}}


async def test_the_process_default_measures_no_column_and_the_callers_vectors_pass_through(
        monkeypatch):
    calls = _fakes(monkeypatch)
    vectors = {155: {"embedding": [0.1, 0.2]}}
    st = _state([_row(1)], seed_vectors=vectors)

    await stage.enrich_pool(_Svc(), st)

    assert calls[1][3:] == (None, None, vectors)


async def test_measured_similarities_fill_the_harvested_ones_in_without_replacing_them(
        monkeypatch):
    async def semantic(*_args, **_kwargs):
        return {(155, "movie"): {(1, "movie"): 0.1, (2, "movie"): 0.4},
                (27205, "movie"): {(2, "movie"): 0.7}}

    _fakes(monkeypatch, semantic_similarity_by_key=semantic)
    st = _state([_row(1), _row(2)], seeds=(155, 27205))

    await stage.enrich_pool(_Svc(), st)

    assert st.seed_sim_by_seed == {(155, "movie"): {(1, "movie"): 0.9, (2, "movie"): 0.4},
                                   (27205, "movie"): {(2, "movie"): 0.7}}


async def test_a_given_vector_replaces_the_harvest_of_its_own_seed_only(monkeypatch):
    """The harvest was measured from the stored vector. A candidate the
    given one could not be compared with has no cosine, not the old one."""
    async def semantic(*_args, seed_vectors=None, given_seeds=None, **_kwargs):
        given_seeds.add((155, "movie"))
        return {(155, "movie"): {(1, "movie"): 0.1}, (27205, "movie"): {(1, "movie"): 0.3}}

    _fakes(monkeypatch, semantic_similarity_by_key=semantic)
    st = _state([_row(1), _row(2)], seeds=(155, 27205),
                seed_vectors={155: {"embedding": [0.1, 0.2]}})
    st.seed_sim_by_seed = {(155, "movie"): {(1, "movie"): 0.9, (2, "movie"): 0.8},
                           (27205, "movie"): {(1, "movie"): 0.7}}

    await stage.enrich_pool(_Svc(), st)

    assert st.seed_sim_by_seed == {(155, "movie"): {(1, "movie"): 0.1},
                                   (27205, "movie"): {(1, "movie"): 0.7}}


async def test_two_titles_with_one_id_are_measured_apart(monkeypatch):
    """The movie and the series that share an id each get their own
    cosine, and the KNN harvest of one of them is not replaced."""
    async def semantic(pool, seeds, candidates, **_kwargs):
        assert candidates == [(42, "movie"), (42, "tv")]
        return {(155, "movie"): {(42, "movie"): 0.2, (42, "tv"): 0.3}}

    _fakes(monkeypatch, semantic_similarity_by_key=semantic)
    st = _state([_row(42), _row(42, "tv")])
    st.seed_sim_by_seed = {(155, "movie"): {(42, "movie"): 0.9}}

    await stage.enrich_pool(_Svc(), st)

    assert st.seed_sim_by_seed == {(155, "movie"): {(42, "movie"): 0.9, (42, "tv"): 0.3}}


async def test_a_failing_measurement_leaves_the_harvested_similarities(monkeypatch):
    async def boom(*_args, **_kwargs):
        raise RuntimeError("no vector extension")

    _fakes(monkeypatch, semantic_similarity_by_key=boom)
    st = _state([_row(1), _row(2)])

    await stage.enrich_pool(_Svc(), st)

    assert st.seed_sim_by_seed == {(155, "movie"): {(1, "movie"): 0.9}}


async def test_an_empty_pool_measures_nothing(monkeypatch):
    calls = _fakes(monkeypatch)
    st = _state([])

    await stage.enrich_pool(_Svc(), st)

    # enrich_by_key returns on an empty list before any query
    assert calls == [("enrich", [])]
    assert st.enriched == {}


# --- outside candidates -----------------------------------------------------


EXTRAS = [_row(7, via="uvec", knn_similarity=0.8), _row(1), _row(155), _row(8, "tv")]


async def test_outside_candidates_join_last_enriched_by_nobody_and_measured_by_nobody(
        monkeypatch):
    calls = _fakes(monkeypatch)
    st = _state([_row(1)], extra_candidates=EXTRAS)

    await stage.enrich_pool(_Svc(), st)

    assert [c["id"] for c in st.candidates] == [1, 7, 8]
    assert calls == [
        ("enrich", [(1, "movie")]),
        ("semantic", [(155, "movie")], [(1, "movie")], None, None, None),
    ]
    assert (7, "movie") not in st.enriched
    assert st.candidates[1] is EXTRAS[0]  # the caller's row, tags and cosine included
    assert st.seen_keys == {(1, "movie"), (7, "movie"), (8, "tv")}


async def test_an_outside_series_sharing_a_pool_movies_id_joins(monkeypatch):
    _fakes(monkeypatch)
    st = _state([_row(42)], seeds=[(155, "movie")],
                extra_candidates=[_row(42), _row(42, "tv"), _row(155, "tv"), _row(155)])
    st.seed_infos = [{"id": 155, "media_type": "movie", "genres": ["Crime"]}]

    await stage.enrich_pool(_Svc(), st)

    # movie 42 is in already and movie 155 is the seed; their series are new
    assert [(c["id"], c["media_type"]) for c in st.candidates] == [
        (42, "movie"), (42, "tv"), (155, "tv")]


async def test_the_factory_runs_only_when_nothing_eager_was_given(monkeypatch):
    _fakes(monkeypatch)
    runs: list = []

    async def factory():
        runs.append(1)
        return EXTRAS[:1]

    eager = _state([_row(1)], extra_candidates=[_row(9)], extra_factory=factory)
    lazy = _state([_row(1)], extra_factory=factory)

    await stage.enrich_pool(_Svc(), eager)
    await stage.enrich_pool(_Svc(), lazy)
    await stage.enrich_pool(_Svc(), lazy)

    assert runs == [1, 1]  # every compute resolves it: a cache hit never gets here
    assert [c["id"] for c in eager.candidates] == [1, 9]
    assert [c["id"] for c in lazy.candidates] == [1, 7]


async def test_a_failing_factory_degrades_to_no_extras(monkeypatch):
    _fakes(monkeypatch)

    async def boom():
        raise RuntimeError("ann index missing")

    st = _state([_row(1)], extra_factory=boom)

    await stage.enrich_pool(_Svc(), st)

    assert [c["id"] for c in st.candidates] == [1]
