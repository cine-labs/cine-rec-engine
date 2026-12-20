"""The contract kit over a real catalog (`cine_rec_engine/layers/testing.py`
with `fixtures = "demo"`): every check of a layer that has every part —
an Enricher that reads the layer's own table through the context, and
the migrations applied twice, among them."""

from __future__ import annotations

import pytest

from cine_rec_engine import db
from cine_rec_engine.layers import FeatureSpec, LayerBase, Migration
from cine_rec_engine.layers import storage
from cine_rec_engine.layers.testing import LayerContract, check_migrations, demo_titles

pytestmark = pytest.mark.integration

INIT = Migration("0001_init", """
    CREATE SCHEMA IF NOT EXISTS ext_whole;
    CREATE TABLE IF NOT EXISTS {t_whole__notes} (
        tmdb_id bigint NOT NULL, media_type text NOT NULL, note text,
        PRIMARY KEY (tmdb_id, media_type));
""")


class Notes:
    """An Enricher that reads the layer's own table — through the context,
    read-only, as a request is."""

    name = "notes"
    scope = "both"
    provides = frozenset({"note"})

    async def enrich(self, ctx, keys):
        rows = await ctx.fetch(
            "SELECT tmdb_id, media_type, note FROM {t_whole__notes}"
            " WHERE (tmdb_id, media_type) IN (SELECT * FROM unnest($1::bigint[], $2::text[]))",
            [key[0] for key in keys], [key[1] for key in keys])
        return {(row["tmdb_id"], row["media_type"]): {"note": row["note"]} for row in rows}


class Noted:
    specs = (FeatureSpec("noted", "carries a note", 0.0),)
    requires = frozenset({"whole.note"})
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[1.0 if cand.ext.get("whole", {}).get("note") else 0.0] for cand in cands]
                for seed in seeds]


class Nothing:
    name = "nothing"
    order = 100
    gate_exempt = True
    max_per_seed = 60

    async def recall(self, ctx, seeds):
        return [[] for _ in seeds]


class ByScore:
    name = "by_score"
    stage = "pre_cache"
    order = 250
    replaces = None

    def rerank(self, ctx, rows):
        return sorted(rows, key=lambda row: -row["score"])


class Whole(LayerBase):
    name = "whole"
    version = "1.0.0"

    def features(self):
        return (Noted(),)

    def enrichers(self):
        return (Notes(),)

    def channels(self):
        return (Nothing(),)

    def rerankers(self):
        return (ByScore(),)

    def migrations(self):
        return [INIT]

    def tables(self):
        return ("notes",)


@pytest.fixture()
async def clean(integration_env):
    """The suite's database with nothing of the layer's in it; the same
    after the test."""
    pool = integration_env["pool"]
    await _wipe(pool)
    try:
        yield pool
    finally:
        await _wipe(pool)


async def _wipe(pool) -> None:
    await pool.execute("DROP SCHEMA IF EXISTS ext_whole CASCADE")
    if await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", storage.TRACKER_TABLE):
        await pool.execute(f"DELETE FROM {storage.TRACKER_TABLE} WHERE layer = 'whole'")


@pytest.fixture()
async def migrated(clean):
    """The layer's tables there, with a note on the thirty best-rated
    titles — the twenty seeds and the first ten candidates: the kit's own
    tests read them before its migration test runs, and a provider whose
    keys nothing carries is not called."""
    await storage.migrate(clean, Whole())
    async with clean.acquire() as conn:
        await db.execute(conn, """
            INSERT INTO {t_whole__notes} (tmdb_id, media_type, note)
            SELECT id, media_type, 'a note' FROM {t_tmdb_media}
            ORDER BY vote_average DESC NULLS LAST, id LIMIT 30""")
    return clean


class TestWholeOverTheCatalog(LayerContract):
    layer = Whole
    fixtures = "demo"
    budget_ms = 100  # a shared machine's timing

    @pytest.fixture
    def pool(self, migrated):
        return migrated  # the suite's own database

    def test_the_titles_are_the_catalogs(self, titles):
        seeds, cands = titles
        assert len(seeds) == 20 and len(cands) >= 1
        assert all(row["title"] for row in seeds) and "director_ids" in cands[0]

    def test_the_enricher_read_the_layers_table_through_the_context(self, entities):
        _seeds, cands = entities
        noted = [cand for cand in cands if cand.ext.get("whole", {}).get("note")]
        assert 1 <= len(noted) <= 10  # what the table holds for the candidates, and no more
        assert all(cand.ext["whole"]["note"] == "a note" for cand in noted)


async def test_the_migrations_apply_once_and_again_as_nothing(clean):
    ran = await check_migrations(clean, Whole())

    assert ran == ["0001_init"]
    assert await clean.fetchval("SELECT to_regclass('ext_whole.notes') IS NOT NULL")
    assert await storage.migrate(clean, Whole()) == []  # and a third time, by the command's path


async def test_a_catalog_too_small_for_both_gives_what_it_has(clean):
    seeds, cands = await demo_titles(clean, n_seeds=20, n_cands=150)

    assert 1 <= len(seeds) <= 20 and len(cands) >= 1
    assert {row["id"] for row in seeds}.isdisjoint(row["id"] for row in cands)
    tiny = await demo_titles(clean, n_seeds=20, n_cands=150)
    assert len(tiny[0]) + len(tiny[1]) <= 170
