"""Stage 7 — the scoring loop: every candidate against every seed, the
weighted average kept.

The scorer itself is locked by golden vectors elsewhere. What is checked
here is the loop around it: which pairs are asked for, with what, and
what becomes of the answers."""

from __future__ import annotations

import pytest

from cine_rec_engine import service
from cine_rec_engine.similar import score as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.shaping import build_seed_weights
from cine_rec_engine.similar.state import SimilarState

HEURISTIC = id(service.HEURISTIC_ACTIVE_LIST)


def _cand(i, **extra) -> dict:
    return {"id": i, "media_type": "movie", "title": f"Title {i}",
            "title_en": f"Title {i}", "genres": ["Crime"], "vote_average": 7.5,
            "poster_path": None, "collection_id": None, "release_year": 2001, **extra}


def _state(candidates, seeds=(155,), **kwargs) -> SimilarState:
    return SimilarState(
        req=resolve_request(list(seeds), **kwargs),
        seed_infos=[{"id": i, "media_type": "movie", "genres": ["Crime"]} for i in seeds],
        candidates=list(candidates),
        enriched={(c["id"], c["media_type"]): {"director_ids": [c["id"] * 10]} for c in candidates},
    )


def _scorer(monkeypatch, pair_score) -> list:
    """Profiles are the entities themselves; the pair score comes from
    `pair_score(seed, cand)`. Every call is recorded as (seed, candidate,
    overview similarity, identity of the weight list)."""
    calls: list = []

    def profile(entity, data, genres_override=None):
        return entity

    def score(sp, cp, cand, cand_data, cand_genres_set, overview_sim, w_list):
        calls.append((sp["id"], cand["id"], overview_sim, id(w_list)))
        return pair_score(sp, cand)

    monkeypatch.setattr(service, "_entity_profile", profile)
    monkeypatch.setattr(service, "_score_pair_fast", score)
    return calls


def test_every_candidate_is_scored_against_every_seed(monkeypatch):
    calls = _scorer(monkeypatch, lambda seed, cand: 2.0)
    st = _state([_cand(1), _cand(2)], seeds=(155, 27205))

    stage.score_candidates(st)

    assert calls == [
        (155, 1, 0.0, HEURISTIC), (27205, 1, 0.0, HEURISTIC),
        (155, 2, 0.0, HEURISTIC), (27205, 2, 0.0, HEURISTIC),
    ]
    assert [r["score"] for r in st.results] == [2.0, 2.0]
    assert st.raw_per_seed == {(1, "movie"): {(155, "movie"): 2.0, (27205, "movie"): 2.0},
                               (2, "movie"): {(155, "movie"): 2.0, (27205, "movie"): 2.0}}


def test_seed_weights_are_influence_and_the_average_is_weighted_by_it(monkeypatch):
    def pair(seed, cand):
        return 9.0 if seed["id"] == 155 else 3.0

    _scorer(monkeypatch, pair)
    st = _state([_cand(1)], seeds=(155, 27205), seed_weights={155: 1.0, 27205: 3.0})

    stage.score_candidates(st)

    # (9.0 * 1 + 3.0 * 1/3) / (1 + 1/3)
    assert st.results[0]["score"] == pytest.approx(7.5)


def test_a_candidate_that_scores_zero_against_one_seed_keeps_the_other(monkeypatch):
    _scorer(monkeypatch, lambda seed, cand: 4.0 if seed["id"] == 155 else 0.0)
    st = _state([_cand(1), _cand(2)], seeds=(155, 27205))

    stage.score_candidates(st)

    assert st.raw_per_seed == {(1, "movie"): {(155, "movie"): 4.0},
                               (2, "movie"): {(155, "movie"): 4.0}}


def test_a_candidate_that_scores_zero_against_every_seed_is_dropped(monkeypatch):
    _scorer(monkeypatch, lambda seed, cand: 0.0 if cand["id"] == 2 else 1.0)
    st = _state([_cand(1), _cand(2)])

    stage.score_candidates(st)

    assert [r["tmdb_id"] for r in st.results] == [1]
    assert st.raw_per_seed == {(1, "movie"): {(155, "movie"): 1.0}}


@pytest.mark.parametrize("titleless", [
    {"title": "", "title_en": ""},
    {"title": "   ", "title_en": None},
    {"title": None, "title_en": "  "},
])
def test_a_title_with_nothing_renderable_is_dropped_though_it_scored(monkeypatch, titleless):
    _scorer(monkeypatch, lambda seed, cand: 5.0)
    st = _state([_cand(1, **titleless), _cand(2, title=None)])

    stage.score_candidates(st)

    assert [r["tmdb_id"] for r in st.results] == [2]
    assert st.results[0]["title"] is None and st.results[0]["title_en"] == "Title 2"


def test_the_result_row_carries_what_the_reranker_and_the_caller_read(monkeypatch):
    _scorer(monkeypatch, lambda seed, cand: 5.0)
    cand = _cand(1, collection_id=42, release_year=1999, poster_path="/p.jpg",
                 vote_average=8.2, genres=["Crime", "Drama"])
    st = _state([cand])

    stage.score_candidates(st)

    assert st.results == [{
        "tmdb_id": 1, "score": 5.0, "title": "Title 1", "title_en": "Title 1",
        "media_type": "movie", "rating": 8.2, "genres": ["Crime", "Drama"],
        "poster_path": "/p.jpg", "collection_id": 42, "release_year": 1999,
        "director_ids": [10],
    }]


def test_a_candidate_without_enrichment_still_scores(monkeypatch):
    _scorer(monkeypatch, lambda seed, cand: 5.0)
    st = _state([_cand(1)])
    st.enriched = {}

    stage.score_candidates(st)

    assert st.results[0]["director_ids"] == []


def test_the_measured_similarity_reaches_the_scorer(monkeypatch):
    calls = _scorer(monkeypatch, lambda seed, cand: 1.0)
    st = _state([_cand(1), _cand(2)], seeds=(155, 27205))
    st.seed_sim_by_seed = {(155, "movie"): {(1, "movie"): 0.8},
                           (27205, "movie"): {(2, "movie"): 0.6}}

    stage.score_candidates(st)

    assert calls == [(155, 1, 0.8, HEURISTIC), (27205, 1, 0.0, HEURISTIC),
                     (155, 2, 0.0, HEURISTIC), (27205, 2, 0.6, HEURISTIC)]


def test_a_movie_and_a_series_sharing_an_id_keep_their_own_similarity_and_scores(
        monkeypatch):
    calls = _scorer(monkeypatch, lambda seed, cand: 3.0 if cand["media_type"] == "tv" else 2.0)
    st = _state([_cand(42), _cand(42, media_type="tv")])
    st.seed_sim_by_seed = {(155, "movie"): {(42, "movie"): 0.8, (42, "tv"): 0.1}}

    stage.score_candidates(st)

    assert calls == [(155, 42, 0.8, HEURISTIC), (155, 42, 0.1, HEURISTIC)]
    assert [(r["tmdb_id"], r["media_type"], r["score"]) for r in st.results] == [
        (42, "movie", 2.0), (42, "tv", 3.0)]
    assert st.raw_per_seed == {(42, "movie"): {(155, "movie"): 2.0},
                               (42, "tv"): {(155, "movie"): 3.0}}


def test_a_solo_model_hands_the_scorer_the_request_weights(monkeypatch):
    calls = _scorer(monkeypatch, lambda seed, cand: 1.0)

    stage.score_candidates(_state([_cand(1)], rec_model="minilm"))

    assert len(calls) == 1 and calls[0][3] != HEURISTIC


def test_the_scoring_names_are_looked_up_at_call_time(monkeypatch):
    """A replacement on the service module is what the stage runs — the
    optional compiled extension installs itself exactly that way."""
    def score(*_args):
        return 42.0

    monkeypatch.setattr(service, "_score_pair_fast", score)
    monkeypatch.setattr(service, "_entity_profile",
                        lambda entity, data, genres_override=None: entity)

    st = _state([_cand(1)])
    stage.score_candidates(st)

    assert st.results[0]["score"] == 42.0


def test_build_seed_weights_inverts_influence():
    seeds = [{"id": 1}, {"id": 2}, {"id": 3}]
    assert build_seed_weights(seeds, None) == [1.0, 1.0, 1.0]
    assert build_seed_weights(seeds, {1: 2.0, 2: 0.5}) == [0.5, 2.0, 1.0]


# --- the gate ---------------------------------------------------------------


@pytest.mark.parametrize(
    "via, cand_genres, seed_genres, passes",
    [
        (None, ["Crime"], ["Crime"], True),
        (None, ["Romance"], ["Crime"], False),
        ("knn", ["Romance"], ["Crime"], True),   # a tagged row is exempt
        (None, [], ["Crime"], True),             # unknown genres are no mismatch
        (None, ["Romance"], [], True),           # a seed with no genres gates nothing
    ],
)
def test_the_gate_agrees_with_the_scorer(via, cand_genres, seed_genres, passes):
    seed = {"id": 155, "genres": seed_genres}
    cand = _cand(1, genres=cand_genres, via=via)
    assert stage.gate_passes(seed, cand, cand_genres) is passes

    sp = service._py_entity_profile(seed, None)
    cp = service._py_entity_profile(cand, {}, genres_override=cand_genres)
    scored = service._py_score_pair_fast(
        sp, cp, cand, {}, set(cand_genres) or None, 0.0,
        list(service.HEURISTIC_WEIGHTS.values()))
    if not passes:
        assert scored == 0.0  # exactly zero, not a small number
