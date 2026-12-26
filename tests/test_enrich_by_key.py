"""The enrichment queries, over the fake catalog: movie 155 and series 155
are two titles with two sets of data."""

from __future__ import annotations

import pytest

import snapshot_harness as h
from cine_rec_engine import queries

MOVIE, SERIES = (155, "movie"), (155, "tv")


@pytest.fixture()
def catalog():
    queries._CINEMATIC_KEYED.clear()
    yield h.FakeCatalog()
    queries._CINEMATIC_KEYED.clear()


def _names(key) -> list:
    return [name for _, name, _ in sorted(h.TITLES[key]["cast"], key=lambda c: c[2])][:5]


async def test_both_titles_get_their_own_entry(catalog):
    got = await queries.enrich_by_key(h.FakePool(catalog), [MOVIE, SERIES, MOVIE])

    assert list(got) == [MOVIE, SERIES]
    for key in (MOVIE, SERIES):
        title = h.TITLES[key]
        assert got[key]["cast_list"] == _names(key)
        assert got[key]["keywords"] == title["keywords"]
        assert got[key]["companies"] == title["companies"]
        assert got[key]["networks"] == title["networks"]
        assert got[key]["collection_id"] == title["collection"]


async def test_a_title_the_catalog_does_not_have_gets_empty_values(catalog):
    got = await queries.enrich_by_key(h.FakePool(catalog), [(27205, "tv")])
    assert got[(27205, "tv")]["cast_ids"] == []
    assert got[(27205, "tv")]["original_language"] is None


async def test_nothing_asked_reads_nothing(catalog):
    assert await queries.enrich_by_key(h.FakePool(catalog), []) == {}
    assert catalog.log == []


@pytest.mark.parametrize("order", [(MOVIE, SERIES), (SERIES, MOVIE)])
async def test_the_bare_id_form_answers_with_the_first_of_the_two(catalog, order):
    got = await queries.enrich_candidates_batch(
        h.FakePool(catalog), [k[0] for k in order], [k[1] for k in order])
    assert list(got) == [155]
    assert got[155]["cast_list"] == _names(order[0])


async def test_without_media_types_the_statements_are_the_id_only_ones(catalog):
    """The contract callers outside the engine rely on: nine reads, in this
    order, each with the ids as its only argument."""
    await queries.enrich_candidates_batch(h.FakePool(catalog), [155, 27205])
    assert catalog.log == [(kind, ([155, 27205],)) for kind in (
        "enrich_directors", "enrich_writers", "enrich_crew_dna", "enrich_cast",
        "enrich_keywords", "enrich_companies", "enrich_networks", "enrich_collection",
        "cinematic")]


@pytest.mark.parametrize("keyed", [True, False])
async def test_cinematic_tags_match_on_the_pair_when_the_table_can(catalog, keyed):
    catalog.cinematic_media_type = keyed
    got = await queries.enrich_by_key(h.FakePool(catalog), [MOVIE, SERIES])

    tags = h.TITLES[MOVIE]["cinematic"]
    assert h.TITLES[SERIES]["cinematic"] is None
    assert got[MOVIE]["narrative"] == tags["narrative_complexity"]
    # a table without media_type cannot tell them apart
    assert got[SERIES]["narrative"] == (None if keyed else tags["narrative_complexity"])


async def test_a_channel_keeps_both_titles_that_share_an_id():
    """The auteur channel dedups its own rows: by the title, not the id."""
    rows = [{"id": 5, "media_type": mt, "popularity": pop, "via_director": True,
             "seed_ordinal": 1, "seed_media_id": 1, "seed_media_type": "movie"}
            for mt, pop in (("movie", 9.0), ("tv", 4.0))]

    class Conn:
        async def fetch(self, _sql, *_args):
            return [dict(r) for r in rows]

    class Pool:
        def acquire(self):
            return h._Acquire(Conn())

    batch, = await queries.generate_director_candidates_batch(Pool(), [(1, "movie")])
    single = await queries.generate_director_candidates(Pool(), 1, "movie")
    for got in (batch, single):
        assert [(r["id"], r["media_type"]) for r in got] == [(5, "movie"), (5, "tv")]
