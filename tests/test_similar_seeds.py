"""Stage 3, the seeds: the catalog rows and the cinematic tags.

The query functions have their own tests; what is checked here is what
the stage asks for — which ids, grouped how — and what it does with the
answer."""

from __future__ import annotations

import asyncpg
import pytest

from cine_rec_engine import queries
from cine_rec_engine.similar import seeds as stage
from cine_rec_engine.similar.state import SimilarState


class _Pool:
    def acquire(self):
        return self


    async def __aenter__(self):
        return self


    async def __aexit__(self, *exc):
        return False


class _Svc:
    pool = _Pool()


CATALOG = {  # (media_type the query was asked for) -> {id: row}
    None: {155: {"id": 155, "media_type": "movie", "title": "Knightfall"},
           27205: {"id": 27205, "media_type": "movie", "title": "Dreamheist"},
           1396: {"id": 1396, "media_type": "tv", "title": "Night Port"}},
    "movie": {155: {"id": 155, "media_type": "movie", "title": "Knightfall"},
              27205: {"id": 27205, "media_type": "movie", "title": "Dreamheist"}},
    "tv": {155: {"id": 155, "media_type": "tv", "title": "Knightfall Tales"},
           1396: {"id": 1396, "media_type": "tv", "title": "Night Port"}},
}


@pytest.fixture()
def asked(monkeypatch) -> list:
    """The batch lookups the stage makes: (ids, media_type)."""
    calls: list = []

    async def fake_batch(_pool, ids, media_type=None):
        calls.append((list(ids), media_type))
        known = CATALOG.get(media_type, {})
        return {i: dict(known[i]) for i in ids if i in known}

    monkeypatch.setattr(stage, "get_movie_info_batch", fake_batch)
    return calls


def _state(tmdb_id, **kwargs) -> SimilarState:
    from cine_rec_engine.similar.resolve import resolve_request

    return SimilarState(req=resolve_request(tmdb_id, **kwargs))


async def test_bare_ids_are_one_lookup_in_request_order(asked):
    st = _state([27205, 155, 424242])

    assert await stage.load_seed_infos(_Svc(), st) is True

    assert asked == [([27205, 155, 424242], None)]
    assert [s["id"] for s in st.seed_infos] == [27205, 155]


async def test_keyed_seeds_are_grouped_by_their_medium(asked):
    st = _state([(155, "movie"), (1396, "tv"), (27205, "movie")])

    assert await stage.load_seed_infos(_Svc(), st) is True

    assert sorted(map(str, asked)) == sorted(["([155, 27205], 'movie')", "([1396], 'tv')"])
    assert [(s["id"], s["media_type"]) for s in st.seed_infos] == [
        (155, "movie"), (1396, "tv"), (27205, "movie")]


async def test_a_movie_and_a_series_with_one_id_are_two_seeds(asked):
    st = _state([(155, "tv"), (155, "movie")])

    await stage.load_seed_infos(_Svc(), st)

    assert sorted(map(str, asked)) == ["([155], 'movie')", "([155], 'tv')"]
    assert [s["title"] for s in st.seed_infos] == ["Knightfall Tales", "Knightfall"]


async def test_a_request_level_medium_narrows_the_lookup(asked):
    st = _state([155, 1396], media_type="tv")

    await stage.load_seed_infos(_Svc(), st)

    assert asked == [([155, 1396], "tv")]
    assert [s["title"] for s in st.seed_infos] == ["Knightfall Tales", "Night Port"]


async def test_no_known_seed_is_false_and_leaves_the_state_empty(asked):
    st = _state([424242])

    assert await stage.load_seed_infos(_Svc(), st) is False
    assert st.seed_infos == []


async def test_an_override_is_the_whole_seed_list_and_never_queries(asked):
    override = {"id": 0, "title": "a heist", "genres": [], "media_type": "movie"}
    st = _state([0, 155], seed_info_override=override)

    assert await stage.load_seed_infos(_Svc(), st) is True

    assert asked == []
    assert st.seed_infos == [{"id": 0, "title": "a heist", "genres": [], "media_type": "movie"}]
    assert override["id"] == 0 and "narrative" not in override  # a copy, not the caller's dict


# --- cinematic tags ---------------------------------------------------------


def _tags(monkeypatch, rows) -> list:
    """What the stage asks the shared lookup: (ids, media_types)."""
    asked: list = []

    async def fake_fetch(conn, media_ids, media_types=None):
        asked.append((list(media_ids), media_types))
        return rows

    monkeypatch.setattr(stage, "fetch_cinematic_tags", fake_fetch)
    return asked


SEEDS = [{"id": 155, "media_type": "movie"}, {"id": 1396, "media_type": "tv"}]


async def test_every_seed_gets_its_tags_and_the_rest_get_none(monkeypatch):
    asked = _tags(monkeypatch, [
        {"media_id": 155, "narrative_complexity": "nonlinear",
         "pacing": "propulsive", "emotional_arc": ["tense", "dark"]},
        {"media_id": 1396, "narrative_complexity": "anthology",
         "pacing": "steady", "emotional_arc": None},
    ])

    await stage.attach_seed_cinematic(_Svc(), SEEDS)

    # each seed's medium travels with its id: TMDB ids collide across media
    assert asked == [([155, 1396], ["movie", "tv"])]
    assert SEEDS[0]["narrative"] == "nonlinear" and SEEDS[0]["pacing"] == "propulsive"
    assert SEEDS[0]["emotional_arc"] == ["tense", "dark"]
    assert (SEEDS[1]["narrative"], SEEDS[1]["pacing"], SEEDS[1]["emotional_arc"]) == (
        "anthology", "steady", [])


async def test_a_seed_without_a_row_keeps_the_features_off(monkeypatch):
    _tags(monkeypatch, [{"media_id": 155, "narrative_complexity": "nonlinear",
                         "pacing": "propulsive", "emotional_arc": ["tense"]}])

    await stage.attach_seed_cinematic(_Svc(), SEEDS)

    assert SEEDS[1]["narrative"] is None and SEEDS[1]["pacing"] is None
    assert SEEDS[1]["emotional_arc"] == []


@pytest.mark.parametrize("error", [RuntimeError("relation does not exist"),
                                   AssertionError("no pool")])
async def test_a_failing_lookup_leaves_the_seeds_as_they_are(monkeypatch, error):
    async def boom(*_args):
        raise error

    monkeypatch.setattr(stage, "fetch_cinematic_tags", boom)
    seeds = [{"id": 155, "media_type": "movie"}]

    await stage.attach_seed_cinematic(_Svc(), seeds)

    assert seeds == [{"id": 155, "media_type": "movie"}]


def test_the_stage_uses_the_shared_query_functions():
    assert stage.get_movie_info_batch is queries.get_movie_info_batch
    assert stage.fetch_cinematic_tags is queries.fetch_cinematic_tags


@pytest.mark.parametrize("error, reported", [
    (asyncpg.UndefinedTableError("no table"), False),
    (asyncpg.UndefinedColumnError("no column"), False),
    (ConnectionError("lost"), True),
])
async def test_only_a_read_that_may_pass_is_reported(monkeypatch, error, reported):
    """What is not installed would mark every answer degraded for good."""
    async def boom(*_args):
        raise error

    monkeypatch.setattr(stage, "fetch_cinematic_tags", boom)
    said = await stage.attach_seed_cinematic(_Svc(), [{"id": 155, "media_type": "movie"}])
    assert (said is error) is reported
