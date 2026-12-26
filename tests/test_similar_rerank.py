"""Stage 8 — rerank: the same-story dedup, the two auteur decays, the
MMR selection, and the rounding.

The pure helpers behind the dedup and the MMR have their own tests (and
the whole stage is under the recorded snapshots). What is checked here
is each stage's own rule: when it applies, what it multiplies, and that
the list is re-sorted after."""

from __future__ import annotations

import pytest

from loguru import logger

from cine_rec_engine import find_similar as fs
from cine_rec_engine.similar import rerank as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState


def _row(i, score, **extra) -> dict:
    return {"tmdb_id": i, "score": score, "media_type": "movie", "genres": ["Crime"],
            "director_ids": [], "collection_id": None, "title_en": f"Title {i}",
            "release_year": 2000 + i, **extra}


def _state(results, seeds=(155,), enriched=None, **kwargs) -> SimilarState:
    seed_infos = [{"id": i, "media_type": "movie", "genres": ["Crime"],
                   "director_ids": [9]} for i in seeds]
    st = SimilarState(req=resolve_request(list(seeds), **kwargs),
                      seed_infos=seed_infos, enriched=enriched or {})
    st.results = list(results)
    return st


def _order(st) -> list:
    return [r["tmdb_id"] for r in st.results]


# --- dedup ------------------------------------------------------------------


def test_dedup_sorts_first_and_keeps_one_slot_per_story():
    st = _state([_row(3, 5.0, collection_id=7, release_year=2010),
                 _row(1, 9.0),
                 _row(2, 8.0, collection_id=7, release_year=2001)])

    stage.dedup_same_story(st)

    # the saga collapses to its first member, the top-scored order holds
    assert _order(st) == [1, 2]


def test_dedup_reaches_the_helper_through_the_seam(monkeypatch):
    monkeypatch.setattr(fs, "_dedup_same_story", lambda rows: rows[-1:])
    st = _state([_row(1, 9.0), _row(2, 8.0), _row(3, 7.0)])

    stage.dedup_same_story(st)

    assert _order(st) == [3]


# --- auteur decay -----------------------------------------------------------


@pytest.fixture()
def decaying(monkeypatch) -> None:
    monkeypatch.setattr(stage, "AUTEUR_DECAY_FACTORS", (1.0, 0.6, 0.3))


def test_each_further_title_of_the_seed_director_decays_harder(decaying):
    by_id = {(i, "movie"): {"director_ids": [9]} for i in (1, 2, 3)}
    st = _state([_row(1, 8.0), _row(2, 9.0), _row(3, 7.5), _row(4, 6.0)], enriched=by_id)

    stage.auteur_decay(st, {9})

    got = {r["tmdb_id"]: r["score"] for r in st.results}
    assert got == {1: pytest.approx(8.0), 2: pytest.approx(5.4),
                   3: pytest.approx(2.25), 4: 6.0}
    assert _order(st) == [1, 4, 2, 3]  # re-sorted after the decay


def test_no_seed_director_or_a_single_factor_means_no_decay(monkeypatch):
    by_id = {(1, "movie"): {"director_ids": [9]}}
    st = _state([_row(1, 8.0)])
    st.enriched = by_id

    stage.auteur_decay(st, set())
    monkeypatch.setattr(stage, "AUTEUR_DECAY_FACTORS", (1.0,))
    stage.auteur_decay(st, {9})

    assert st.results[0]["score"] == 8.0


def test_a_result_with_no_director_in_common_is_left_alone(decaying):
    st = _state([_row(1, 8.0), _row(2, 7.0)], enriched={(1, "movie"): {"director_ids": [77]}})

    stage.auteur_decay(st, {9})

    assert [r["score"] for r in st.results] == [8.0, 7.0]


# --- genre-conditional decay ------------------------------------------------


def test_a_same_director_title_outside_the_seeds_genres_is_decayed(monkeypatch):
    monkeypatch.setattr(stage, "GENRE_MISMATCH_AUTEUR_FACTOR", 0.5)
    by_id = {(i, "movie"): {"director_ids": [9]} for i in (1, 2)}
    st = _state([_row(1, 9.0, genres=["Romance"]), _row(2, 8.0, genres=["Crime", "Drama"]),
                 _row(3, 7.0, genres=["Romance"])], enriched=by_id)

    stage.genre_mismatch_auteur(st, {9})

    assert [(r["tmdb_id"], r["score"]) for r in st.results] == [
        (2, 8.0), (3, 7.0), (1, 4.5)]


def test_without_a_seed_director_nothing_is_decayed():
    st = _state([_row(1, 9.0, genres=["Romance"])])

    stage.genre_mismatch_auteur(st, set())

    assert st.results[0]["score"] == 9.0


# --- MMR --------------------------------------------------------------------


@pytest.mark.parametrize(
    "enabled, limit, lam, count, runs",
    [
        (True, 5, 0.7, 10, True),
        (True, 5, 0.7, 5, False),    # nothing to choose from
        (True, 5, 1.0, 10, False),   # the λ=1 control
        (True, None, 0.7, 10, False),
        (False, 5, 0.7, 10, False),
    ],
)
def test_mmr_runs_only_when_it_has_something_to_do(monkeypatch, enabled, limit, lam,
                                                   count, runs):
    monkeypatch.setattr(stage, "MMR_ENABLED", enabled)
    monkeypatch.setattr(stage, "MMR_LAMBDA", lam)
    asked: list = []
    monkeypatch.setattr(fs, "_mmr_order", lambda rows, lam, k: asked.append((lam, k)) or rows[:k])
    st = _state([_row(i, 10.0 - i) for i in range(1, count + 1)], limit=limit)

    stage.mmr_select(st)

    assert asked == ([(0.7, 5)] if runs else [])


# --- the stage as a whole ---------------------------------------------------


def test_the_four_steps_run_in_order_sharing_the_seed_directors(monkeypatch):
    trail: list = []

    def step(name):
        def fn(st, *args):
            trail.append((name, args))
        return fn

    monkeypatch.setattr(stage, "dedup_same_story", step("dedup"))
    monkeypatch.setattr(stage, "auteur_decay", step("auteur"))
    monkeypatch.setattr(stage, "genre_mismatch_auteur", step("genre"))
    monkeypatch.setattr(stage, "mmr_select", step("mmr"))

    stage.rerank(_state([], seeds=(155, 27205)))

    assert trail == [("dedup", ()), ("auteur", ({9},)), ("genre", ({9},)), ("mmr", ())]


def test_final_scores_are_rounded_to_three_decimals():
    st = _state([_row(1, 7.123456), _row(2, 2.0004999)])

    stage.finalize_scores(st)

    assert [r["score"] for r in st.results] == [7.123, 2.0]


def test_the_log_line_names_the_request():
    messages: list = []
    handler = logger.add(messages.append, level="INFO", format="{message}")
    try:
        st = _state([_row(1, 7.0), _row(2, 6.0)], limit=20, randomness=0.3)
        st.movie_ratio = 0.5
        stage.finalize_scores(st)
    finally:
        logger.remove(handler)

    assert len(messages) == 1
    assert "1 seeds -> 2 results" in messages[0]
    assert "movie_ratio=50%" in messages[0] and "limit=20" in messages[0]
    assert "randomness=0.3" in messages[0]


def test_a_series_does_not_decay_for_the_movie_that_shares_its_id(decaying):
    """Movie 1 is by the seed's director; series 1 is not."""
    st = _state([_row(1, 8.0), _row(2, 7.5), {**_row(1, 7.0), "media_type": "tv"}],
                enriched={(1, "movie"): {"director_ids": [9]},
                          (2, "movie"): {"director_ids": [9]}})

    stage.auteur_decay(st, {9})

    assert {(r["tmdb_id"], r["media_type"]): r["score"] for r in st.results} == {
        (1, "movie"): pytest.approx(8.0), (2, "movie"): pytest.approx(4.5), (1, "tv"): 7.0}
