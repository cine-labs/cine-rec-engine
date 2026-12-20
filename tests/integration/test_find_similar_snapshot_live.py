"""The snapshot matrix against the demo database.

tests/test_find_similar_snapshot.py locks the orchestration offline,
against a fake catalog. This twin runs the same requests for real —
real SQL, real enrichment, real embeddings — and checks the property an
offline double cannot: on live data, the cache-hit path and the compute
path return the same list.
"""

from __future__ import annotations

import pytest

from cine_rec_engine import cache as cache_mod

pytestmark = pytest.mark.integration


def _use_this_cache(monkeypatch, cache) -> None:
    """The test's own in-process cache, whatever the shell says about
    Redis."""
    monkeypatch.setattr(cache_mod, "_client", None)
    monkeypatch.setattr(cache_mod, "_redis_cache", None)
    monkeypatch.setattr(cache_mod, "_client_checked", True)
    monkeypatch.setattr(cache_mod, "_fallback", cache)


def _extra_rows() -> list[dict]:
    """Rows as a caller's ANN hands them over."""
    base = {"overview": "", "overview_en": "", "poster_path": None,
            "collection_id": None, "via": "uvec"}
    return [
        {**base, "id": 680, "media_type": "movie", "title": "Pulp Fiction",
         "title_en": "Pulp Fiction", "vote_average": 8.9, "vote_count": 22000,
         "popularity": 70.0, "release_year": 1994,
         "genres": ["Crime", "Drama"], "knn_similarity": 0.8},
        {**base, "id": 27205, "media_type": "movie", "title": "Inception",
         "title_en": "Inception", "vote_average": 8.8, "vote_count": 34000,
         "popularity": 85.0, "release_year": 2010,
         "genres": ["Action", "Adventure", "Sci-Fi"], "knn_similarity": 0.6},
    ]


LIVE_CASES: dict[str, dict] = {
    "single": dict(args=(155,), kwargs=dict(limit=20)),
    "single_all": dict(args=(155,)),
    "five": dict(args=([155, 27205, 680, 11, 762],), kwargs=dict(limit=30)),
    "cross_keys": dict(args=([(155, "movie"), (1396, "tv")],), kwargs=dict(limit=30)),
    "cross_flag": dict(args=(155,), kwargs=dict(limit=25, allow_cross_media=True)),
    "filters": dict(args=(155,), kwargs=dict(limit=20),
                    filters={"year_min": 1990, "year_max": 2015}),
    "solo": dict(args=(155,), kwargs=dict(limit=20, rec_model="minilm")),
    "mmr": dict(args=([155, 27205],), kwargs=dict(limit=12)),
    "extra": dict(args=(155,), kwargs=dict(limit=20, extra_candidates=_extra_rows())),
    "user": dict(args=(155,), kwargs=dict(limit=20, user_id=424242, exclude=set())),
}


def _shape(rows: list[dict]) -> list[tuple]:
    return [(r["tmdb_id"], r["media_type"], round(r["score"], 3)) for r in rows]


@pytest.mark.parametrize("case", sorted(LIVE_CASES))
async def test_hit_path_matches_compute_path_live(case, integration_env, monkeypatch):
    spec = LIVE_CASES[case]
    svc = integration_env["service"]
    _use_this_cache(monkeypatch, cache_mod._TTLCache())

    computed = await svc.find_similar(*spec["args"], **spec.get("kwargs", {}))
    cached = await svc.find_similar(*spec["args"], **spec.get("kwargs", {}))

    assert len(computed) >= 3, f"{case}: the demo catalog should recall"
    # not "sorted by score": the media-type balance interleaves on purpose
    assert _shape(cached) == _shape(computed)
