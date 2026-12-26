"""The resolve stage and the cache key — pure functions, no I/O.

`resolve_request` normalizes the arguments and rejects bad input before
anything touches a database; `build_cache_key` has to follow every
argument that changes the result and no other.
"""

from __future__ import annotations

import dataclasses

import pytest

from cine_rec_engine.similar import resolve
from cine_rec_engine.similar.state import MAX_SEEDS


class _Svc:
    CACHE_PREFIX = "rec:"


def _resolve(tmdb_id=155, **kwargs):
    return resolve.resolve_request(tmdb_id, **kwargs)


def _key(tmdb_id=155, **kwargs):
    return resolve.build_cache_key(_Svc(), _resolve(tmdb_id, **kwargs))


def test_an_int_is_one_seed_and_tuples_carry_their_medium():
    bare = _resolve(155)
    assert bare.tmdb_ids == [155] and bare.seed_media_types == {}

    keyed = _resolve([(155, "movie"), (1396, "tv"), (762, "movie")])
    assert keyed.tmdb_ids == [155, 1396, 762]
    assert keyed.seed_media_types == {155: "movie", 1396: "tv", 762: "movie"}


def test_the_seeds_are_the_titles_asked_for():
    assert _resolve([(155, "movie"), (155, "tv")]).seeds == ((155, "movie"), (155, "tv"))
    assert _resolve([155, 27205]).seeds == ((155, None), (27205, None))
    assert _resolve([155], media_type="tv").seeds == ((155, "tv"),)


def test_the_key_tells_a_movie_and_series_pair_from_either_twice():
    both = _key([(155, "movie"), (155, "tv")])
    assert both == _key([(155, "tv"), (155, "movie")])
    assert both not in (_key([(155, "tv"), (155, "tv")]), _key([(155, "movie"), (155, "movie")]))


def test_seeds_are_capped_at_twenty():
    many = list(range(1, 30))
    assert _resolve(many).tmdb_ids == many[:MAX_SEEDS]

    keyed = _resolve([(i, "movie") for i in many])
    assert keyed.tmdb_ids == many[:MAX_SEEDS]
    assert set(keyed.seed_media_types) == set(keyed.tmdb_ids)


def test_a_known_model_key_resolves_its_column_and_cosine_weight():
    ensemble = _resolve(155, rec_model="ensemble")
    assert ensemble.model_key == "ensemble" and ensemble.emb_column is None
    assert ensemble.score_weights is None

    solo = _resolve(155, rec_model="minilm")
    assert solo.emb_column == "embedding_minilm"
    assert solo.score_weights["cosine_sim"] == 10.0


def test_the_request_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _resolve(155).limit = 20


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(filters={"year_min": 1850}), "year_min out of range"),
        (dict(filters={"year_min": 2000, "year_max": 1990}), "year_min must be <="),
        (dict(filters={"max_runtime": 0}), "max_runtime out of range"),
        (dict(explore=0.7), "explore must be"),
        (dict(sync_mode="sometimes"), "sync_mode must be"),
    ],
)
def test_bad_input_is_rejected_with_its_reason(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _resolve(155, **kwargs)


def test_defaults_and_overrides_for_the_two_modes():
    defaults = _resolve(155)
    assert defaults.explore_share == resolve.EXPLORE_SHARE
    assert defaults.sync_mode == resolve.SYNC_MODE
    assert defaults.session_filters is None
    overridden = _resolve(155, explore=0.25, sync_mode="background",
                          filters={"genre_ids": [28]})
    assert overridden.explore_share == 0.25 and overridden.sync_mode == "background"
    assert overridden.session_filters["genre_ids"] == [28]


def test_the_key_follows_every_result_changing_argument():
    base = _key()
    assert _key() == base

    assert _key(27205) != base                              # the seeds
    assert _key([(155, "movie")]) != base                   # the seed's medium
    assert _key(limit=20) != base                           # the limit
    assert _key(limit=20) != _key(limit=30)
    assert _key(randomness=0.1) != base                     # the noise
    assert _key(seed_weights={155: 2.0}) != base            # the seed weights
    assert _key(allow_cross_media=True) != base             # the media scope
    assert _key(rec_model="minilm") != base                 # the model
    assert _key(filters={"year_min": 1990}) != base         # the session filters
    assert _key(extra_candidates=[{"id": 1}]) != base       # outside candidates
    assert _key(extra_factory=lambda: []) != base           # ...or their factory
    assert _key(extra_candidates=[{"id": 1}, {"id": 2}]) != _key(extra_candidates=[{"id": 1}])


def test_the_key_ignores_what_runs_after_the_cache():
    """The exclusion set, the tilt and the exploration are applied to the
    cached copy, so they must not split the entry — and neither may the
    sync mode, which only warms a channel."""
    base = _key()
    after = _key(user_id=7, exclude=set(), user_context={}, explore=0.2,
                 sync_mode="background")
    assert after == base


def test_the_key_does_not_depend_on_dict_order_or_on_excess_decimals():
    first = _key([155, 27205], seed_weights={155: 1.0, 27205: 2.0},
                 filters={"year_min": 1990, "genre_ids": [28, 12]})
    second = _key([155, 27205], seed_weights={27205: 2.0, 155: 1.0},
                  filters={"genre_ids": [12, 28], "year_min": 1990})
    assert first == second
    assert _key(randomness=0.1) == _key(randomness=0.10001)
    assert _key(randomness=0.1) != _key(randomness=0.11)


def test_a_caller_supplied_seed_is_part_of_the_key():
    """/by-text's seed is the query, under the same id every time."""
    query = dict(id=0, title="a heist", overview="a heist")
    base = _key([0], seed_info_override=query)
    assert _key([0], seed_info_override=dict(reversed(list(query.items())))) == base
    assert _key([0], seed_info_override={**query, "title": "a wedding"}) != base
    assert _key([0], seed_info_override=query,
                seed_vectors={0: {"embedding": [0.1, 0.2]}}) != base
    assert _key([0]) != base
    # without such a seed the component is a constant
    assert ":cs=none:" in _key()
