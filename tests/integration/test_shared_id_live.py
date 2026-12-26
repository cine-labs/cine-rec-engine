"""A movie and a series that share a TMDB id, on a real database: each
keeps its own people, keywords, companies, language and similarity —
whether one of them is a candidate or both are."""

from __future__ import annotations

import pytest
from loguru import logger

import shared_id_titles as titles
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import db, queries, scoring
from cine_rec_engine.similar import recall

pytestmark = pytest.mark.integration

MOVIE, SERIES = (titles.SHARED, "movie"), (titles.SHARED, "tv")


@pytest.fixture()
async def shared(integration_env, monkeypatch):
    pool = integration_env["pool"]

    async def no_cache():
        return None

    monkeypatch.setattr(fs, "_get_cache", no_cache)
    monkeypatch.setattr(cache_mod, "_fallback", None, raising=False)
    await titles.remove(pool)
    await titles.add(pool)
    try:
        yield integration_env
    finally:
        await titles.remove(pool)


async def _scores(env, **kwargs) -> dict:
    rows = await env["service"].find_similar([(titles.SEED, "movie")], limit=None, **kwargs)
    return {(r["tmdb_id"], r["media_type"]): r["score"] for r in rows}


async def test_one_of_the_two_is_enriched_with_its_own_data_only(shared):
    pool = shared["pool"]
    movie = (await queries.enrich_candidates_batch(pool, [titles.SHARED], ["movie"]))[titles.SHARED]
    series = (await queries.enrich_candidates_batch(pool, [titles.SHARED], ["tv"]))[titles.SHARED]

    assert movie["cast_ids"] == [990_001, 990_002]
    assert (movie["composer_ids"], movie["dp_ids"]) == ([990_003], [990_004])
    assert (movie["director_ids"], movie["writer_ids"]) == ([990_005], [990_011])
    assert movie["keywords"] == ["shared id desert"]
    assert (movie["companies"], movie["networks"]) == (["Shared Id Movie Co"], [])
    assert (movie["collection_id"], movie["original_language"]) == (990_700, "en")

    assert series["cast_ids"] == [990_006, 990_007]
    assert (series["composer_ids"], series["dp_ids"]) == ([990_008], [990_009])
    assert (series["director_ids"], series["writer_ids"]) == ([990_012], [])
    assert sorted(series["keywords"]) == ["shared id clockwork", "shared id harbor"]
    assert (series["companies"], series["networks"]) == (
        ["Shared Id Series Co"], ["Shared Id Network"])
    assert (series["collection_id"], series["original_language"]) == (None, "ja")


@pytest.mark.parametrize("knn", [True, False])
async def test_the_movies_score_does_not_depend_on_the_series_with_its_id(
        shared, monkeypatch, knn):
    """Alone in the catalog, next to the series, and with both of them
    candidates: the movie is the same movie. With the KNN channel off no
    cosine is harvested, and each comes from the batched query."""
    pool = shared["pool"]
    if not knn:
        async def none(*_args, **_kwargs):
            return []

        monkeypatch.setattr(recall, "generate_knn_candidates", none)
    next_to_it = await _scores(shared)
    both = await _scores(shared, allow_cross_media=True)
    assert MOVIE in next_to_it and SERIES not in next_to_it
    assert MOVIE in both

    await titles.remove(pool)
    await titles.add(pool, only={("movie", titles.SEED), ("movie", titles.SHARED)})
    alone = await _scores(shared)

    assert next_to_it[MOVIE] == both[MOVIE] == alone[MOVIE]


async def test_both_as_candidates_keep_their_own_directors(shared):
    rows = await shared["service"].find_similar(
        [(titles.SEED, "movie"), (1396, "tv")], limit=None, allow_cross_media=True)
    found = {(r["tmdb_id"], r["media_type"]): r["director_ids"] for r in rows}
    assert found[MOVIE] == [990_005]
    assert found[SERIES] == [990_012]


COLUMN = dict(columns=["embedding_minilm"], weights=[1.0])


async def test_each_of_the_two_has_the_cosine_of_its_own_embedding(shared):
    pool, seed = shared["pool"], (titles.SEED, "movie")
    got = await scoring.semantic_similarity_by_key(pool, [seed], [MOVIE, SERIES], **COLUMN)
    assert got == {seed: {MOVIE: pytest.approx(0.9, abs=1e-3), SERIES: pytest.approx(0.6)}}

    # as seeds too, and with only one of them asked for
    got = await scoring.semantic_similarity_by_key(pool, [MOVIE, SERIES], [seed], **COLUMN)
    assert got == {MOVIE: {seed: pytest.approx(0.9, abs=1e-3)}, SERIES: {seed: pytest.approx(0.6)}}
    got = await scoring.semantic_similarity_by_key(pool, [MOVIE], [seed, SERIES], **COLUMN)
    assert list(got) == [MOVIE] and got[MOVIE].keys() == {seed, SERIES}


async def test_the_bare_id_form_still_answers_by_id_with_the_series(shared):
    got = await scoring.semantic_overview_similarity_batch(
        shared["pool"], [titles.SEED], [titles.SHARED], **COLUMN)
    assert got == {titles.SEED: {titles.SHARED: pytest.approx(0.6)}}


def _vector(x: float, y: float) -> list:
    return [x, y] + [0.0] * 382


async def test_a_given_seed_vector_stands_in_for_one_the_catalog_lacks(shared):
    """`seed_vectors` is what a caller computed for a seed whose own
    column is NULL: the cosines are measured from it."""
    pool, seed = shared["pool"], (titles.SEED, "movie")
    await db.execute(pool, "UPDATE {t_tmdb_movies} SET embedding_minilm = NULL WHERE id = $1",
                     titles.SEED)
    keys = [MOVIE, SERIES]
    assert await scoring.semantic_similarity_by_key(pool, [seed], keys, **COLUMN) == {}

    given = {titles.SEED: {"embedding_minilm": _vector(1.0, 0.0)}}
    got = await scoring.semantic_similarity_by_key(
        pool, [seed], keys, **COLUMN, seed_vectors=given)
    assert got == {seed: {MOVIE: pytest.approx(0.9, abs=1e-3), SERIES: pytest.approx(0.6)}}
    got = await scoring.semantic_overview_similarity_batch(
        pool, [titles.SEED], [titles.SHARED], **COLUMN, seed_vectors=given)
    assert got == {titles.SEED: {titles.SHARED: pytest.approx(0.6)}}
    # and the form for one seed, which reads both media of a bare id
    got = await scoring.semantic_overview_similarity(
        pool, titles.SEED, [titles.SEED, 1396], **COLUMN, seed_vectors=given[titles.SEED])
    assert titles.SEED not in got and 0.0 <= got[1396] <= 1.0


async def test_a_given_vector_serves_a_seed_that_is_not_in_the_catalog(shared):
    """/by-text's seed is virtual: id 0, no row anywhere."""
    got = await scoring.semantic_similarity_by_key(
        shared["pool"], [(0, "movie")], [MOVIE, SERIES], **COLUMN,
        seed_vectors={0: {"embedding_minilm": _vector(0.0, 1.0)}})
    assert got == {(0, "movie"): {MOVIE: pytest.approx(0.436, abs=1e-3),
                                  SERIES: pytest.approx(0.8)}}


async def test_a_given_vector_joins_the_columns_the_seed_has(shared):
    """A seed with only part of the blend: the given column is blended
    with the stored one, and no candidate is lost for it. The other seed
    of the request keeps its stored vectors."""
    pool, seed = shared["pool"], (titles.SEED, "movie")
    for table in ("tmdb_movies", "tmdb_tv"):
        await db.execute(pool, f"ALTER TABLE {{t_{table}}} ADD COLUMN embedding_blend vector(384)")
    try:
        for table in ("tmdb_movies", "tmdb_tv"):
            await db.execute(
                pool, f"UPDATE {{t_{table}}} SET embedding_blend = embedding_minilm"
                      " WHERE id = $1", titles.SHARED)
        blend = dict(columns=["embedding_minilm", "embedding_blend"], weights=[3.0, 1.0])
        given = {titles.SEED: {"embedding_blend": _vector(0.0, 1.0)}}
        got = await scoring.semantic_similarity_by_key(
            pool, [seed, MOVIE], [SERIES], **blend, seed_vectors=given)
        assert got[seed] == {SERIES: pytest.approx(0.75 * 0.6 + 0.25 * 0.8)}
        plain = await scoring.semantic_similarity_by_key(pool, [MOVIE], [SERIES], **blend)
        assert got[MOVIE] == plain[MOVIE]
    finally:
        for table in ("tmdb_movies", "tmdb_tv"):
            await db.execute(pool, f"ALTER TABLE {{t_{table}}} DROP COLUMN embedding_blend")


async def test_find_similar_scores_with_the_given_vector(shared):
    """The whole path: a seed whose embedding was given scores its
    candidates as the same seed with the embedding stored."""
    stored = await _scores(shared)
    await db.execute(shared["pool"],
                     "UPDATE {t_tmdb_movies} SET embedding_minilm = NULL WHERE id = $1",
                     titles.SEED)
    without = await _scores(shared)
    given = await _scores(
        shared, seed_vectors={titles.SEED: {"embedding_minilm": _vector(1.0, 0.0)}})
    assert without[MOVIE] != stored[MOVIE]
    assert given[MOVIE] == stored[MOVIE]


async def _store(pool, x: float, y: float) -> None:
    await db.execute(pool, "UPDATE {t_tmdb_movies} SET embedding_minilm = $2::text::vector"
                           " WHERE id = $1", titles.SEED, str(_vector(x, y)))


async def test_a_given_vector_is_used_instead_of_the_stored_one(shared):
    pool, seed = shared["pool"], (titles.SEED, "movie")
    got = await scoring.semantic_similarity_by_key(
        pool, [seed], [MOVIE, SERIES], **COLUMN,
        seed_vectors={titles.SEED: {"embedding_minilm": _vector(0.0, 1.0)}})
    assert got == {seed: {MOVIE: pytest.approx(0.436, abs=1e-3), SERIES: pytest.approx(0.8)}}


async def test_a_given_vector_scores_the_rows_of_the_knn_channel_too(shared):
    """The KNN channel searches by the stored vector and brings its
    cosines along; with a vector given, those are not the seed's."""
    given = await _scores(
        shared, seed_vectors={titles.SEED: {"embedding_minilm": _vector(0.0, 1.0)}})
    before = await _scores(shared)
    await _store(shared["pool"], 0.0, 1.0)
    stored = await _scores(shared)
    assert before[MOVIE] != stored[MOVIE]
    assert given[MOVIE] == stored[MOVIE]


async def test_a_given_vector_of_another_dimension_is_dropped_alone(shared):
    """It costs neither the request's other seeds nor its own seed's
    stored vectors, and the warning says which one it was."""
    pool, seed = shared["pool"], (titles.SEED, "movie")
    plain = await scoring.semantic_similarity_by_key(pool, [seed, MOVIE], [SERIES], **COLUMN)
    seen: list = []
    sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
    try:
        got = await scoring.semantic_similarity_by_key(
            pool, [seed, MOVIE], [SERIES], **COLUMN,
            seed_vectors={titles.SEED: {"embedding_minilm": [0.125, 0.25, 0.5]}})
    finally:
        logger.remove(sink)
    assert got == plain and got.keys() == {seed, MOVIE}
    assert len(seen) == 1 and str(titles.SEED) in seen[0] and "embedding_minilm" in seen[0]
    assert "0.125" not in seen[0]

    seeds = [(titles.SEED, "movie"), (27205, "movie")]
    service = shared["service"]
    rows = await service.find_similar(seeds, limit=None)
    bad = await service.find_similar(
        seeds, limit=None, seed_vectors={titles.SEED: {"embedding_minilm": [0.125, 0.25, 0.5]}})
    assert bad == rows


async def test_the_genre_channel_brings_both_titles_from_its_two_slices(shared):
    """The series has the votes and the movie only the rating: the second
    slice must not take the movie for the title it already has."""
    pool = shared["pool"]
    await db.execute(pool, "UPDATE {t_tmdb_movies} SET vote_count = 500, vote_average = 9.9"
                           " WHERE id = $1", titles.SHARED)
    await db.execute(pool, "UPDATE {t_tmdb_tv} SET vote_count = 10000000 WHERE id = $1",
                     titles.SHARED)
    rows = await queries.generate_candidates(
        pool, titles.SEED, ["Drama"], "movie", limit=5, allow_cross_media=True)
    assert {MOVIE, SERIES} <= {(r["id"], r["media_type"]) for r in rows}


async def test_the_why_of_a_series_reads_the_series(shared):
    """The seed shares its cast, keywords and company with the series and
    nothing with the movie that has the same id."""
    async def why(key):
        row = {"tmdb_id": key[0], "media_type": key[1], "genres": ["Drama"], "rating": 8.0}
        got = await shared["service"].explain_results([row], (titles.SEED, "movie"))
        return got["why_scores"][str(titles.SHARED)]

    series, movie = await why(SERIES), await why(MOVIE)
    assert {"cast_sim", "keyword_sim"} <= series.keys(), series
    assert not {"cast_sim", "keyword_sim"} & movie.keys(), movie
