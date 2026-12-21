"""Stage 4 — the four core recall channels, and the merge that folds
their rows into one pool.

The query functions have their own tests. What is checked here is how
the stage calls them, and what it does with what they return."""

from __future__ import annotations

import asyncio

import pytest

from cine_rec_engine import metrics
from cine_rec_engine.similar import recall as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState


def _row(i, **extra) -> dict:
    return {"id": i, "media_type": "movie", **extra}


class _Svc:
    pool = object()


def _seeds(*ids) -> list:
    return [{"id": i, "media_type": "movie", "genres": ["Crime"]} for i in ids]


def _state(tmdb_id=155, seeds=None) -> SimilarState:
    return SimilarState(req=resolve_request(tmdb_id), seed_infos=seeds or _seeds(155))


def _fake(monkeypatch, **overrides) -> list:
    """Every query answers [] unless overridden; each call is recorded."""
    asked: list = []

    async def genre(pool, sid, genres, mt, limit=None, allow_cross_media=None):
        asked.append(("genre", sid, list(genres), mt, limit, allow_cross_media))
        return []

    async def knn(pool, sid, mt, limit=None, allow_cross_media=None,
                  emb_column=None, vote_floor=None):
        asked.append(("KNN", sid, limit, emb_column, vote_floor))
        return []

    async def tmdb_batch(pool, pairs):
        asked.append(("TMDB-recs", list(pairs)))
        return [[] for _ in pairs]

    async def tmdb_one(pool, sid, mt):
        asked.append(("TMDB-recs-one", sid))
        return []

    async def director_batch(pool, pairs):
        asked.append(("director", list(pairs)))
        return [[] for _ in pairs]

    async def director_one(pool, sid, mt):
        asked.append(("director-one", sid))
        return []

    fakes = dict(generate_candidates=genre, generate_knn_candidates=knn,
                 generate_tmdb_rec_candidates_batch=tmdb_batch,
                 generate_tmdb_rec_candidates=tmdb_one,
                 generate_director_candidates_batch=director_batch,
                 generate_director_candidates=director_one)
    fakes.update(overrides)
    for name, fn in fakes.items():
        monkeypatch.setattr(stage, name, fn)
    return asked


def test_four_channels_in_a_fixed_order():
    assert [(ch.name, ch.order) for ch in stage.CORE_CHANNELS] == [
        ("genre", 0), ("KNN", 1), ("TMDB-recs", 2), ("director", 3)]


async def test_every_channel_runs_for_every_seed(monkeypatch):
    asked = _fake(
        monkeypatch,
        generate_tmdb_rec_candidates_batch=_returns([[_row(1)], [_row(2)]]),
        generate_director_candidates_batch=_returns([[], [_row(3)]]),
    )
    st = _state([(155, "movie"), (27205, "movie")], _seeds(155, 27205))

    await stage.recall_pool(_Svc(), st)

    assert st.channel_names == ("genre", "KNN", "TMDB-recs", "director")
    assert st.channel_rows[2] == [[_row(1)], [_row(2)]]
    assert st.channel_rows[3] == [[], [_row(3)]]
    assert ("genre", 155, ["Crime"], "movie", 60, False) in asked
    assert ("genre", 27205, ["Crime"], "movie", 60, False) in asked
    assert ("KNN", 155, stage.KNN_CANDIDATES_PER_SEED, None, 100) in asked


def _returns(value):
    async def fn(*_args, **_kwargs):
        return value
    return fn


async def test_the_request_scopes_the_lookups(monkeypatch):
    asked = _fake(monkeypatch)
    req = resolve_request([(155, "movie")], allow_cross_media=True, rec_model="minilm")
    st = SimilarState(req=req, seed_infos=_seeds(155))

    await stage.recall_pool(_Svc(), st)

    assert [a[:2] for a in asked if a[0] == "genre"] == [("genre", 155)]
    genre_call = next(a for a in asked if a[0] == "genre")
    knn_call = next(a for a in asked if a[0] == "KNN")
    assert genre_call[5] is True                      # both media
    assert ("TMDB-recs", [(155, "movie")]) in asked   # one batch per channel
    assert ("director", [(155, "movie")]) in asked
    assert knn_call[2:] == (stage.KNN_CANDIDATES_PER_SEED, "embedding_minilm", 100)


@pytest.mark.parametrize("flag, floor", [("true", 100), ("false", None), (None, 100)])
async def test_the_loose_knn_vote_floor_follows_the_env_flag(monkeypatch, flag, floor):
    asked = _fake(monkeypatch)
    if flag is None:
        monkeypatch.delenv("ENABLE_KNN_FINETUNED", raising=False)
    else:
        monkeypatch.setenv("ENABLE_KNN_FINETUNED", flag)

    await stage.recall_pool(_Svc(), _state())

    assert next(a for a in asked if a[0] == "KNN")[4] is floor


async def test_a_failing_batch_falls_back_to_one_lookup_per_seed(monkeypatch):
    async def boom(pool, pairs):
        raise RuntimeError("statement timeout")

    async def one(pool, sid, mt):
        return [_row(sid * 10)]

    _fake(monkeypatch, generate_tmdb_rec_candidates_batch=boom,
          generate_tmdb_rec_candidates=one)
    st = _state([(155, "movie"), (27205, "movie")], _seeds(155, 27205))

    await stage.recall_pool(_Svc(), st)

    assert st.channel_rows[2] == [[_row(1550)], [_row(272050)]]


async def test_a_failing_seed_lookup_stays_in_its_slot_as_the_error(monkeypatch):
    async def knn(pool, sid, mt, **_kwargs):
        if sid == 155:
            raise RuntimeError("no vector")
        return [_row(7, knn_similarity=0.5)]

    _fake(monkeypatch, generate_knn_candidates=knn)
    st = _state([(155, "movie"), (27205, "movie")], _seeds(155, 27205))

    await stage.recall_pool(_Svc(), st)

    assert isinstance(st.channel_rows[1][0], RuntimeError)
    assert st.channel_rows[1][1] == [_row(7, knn_similarity=0.5)]


def test_a_whole_channel_failing_degrades_every_seed():
    err = asyncio.CancelledError("gone")
    assert stage.CoreChannel.per_seed(err, 3) == [err, err, err]
    rows = [[], []]
    assert stage.CoreChannel.per_seed(rows, 2) is rows


# --- the merge --------------------------------------------------------------


def _pooled(rows_by_channel, seeds=(155,), tmdb_ids=(155,)) -> SimilarState:
    st = _state(list(tmdb_ids), _seeds(*seeds))
    st.channel_names = ("genre", "KNN", "TMDB-recs", "director")
    st.channel_rows = rows_by_channel
    stage.assemble_pool(st)
    return st


def test_the_merge_is_seed_major_then_channel_minor_so_the_first_row_seen_wins():
    st = _pooled(
        [
            [[_row(1, via="genre")], [_row(2)]],            # genre
            [[_row(3, via="knn")], [_row(1, via="knn")]],   # KNN
            [[], []],                                       # TMDB-recs
            [[_row(9)], [_row(3, via="director")]],         # director
        ],
        seeds=(155, 27205), tmdb_ids=(155, 27205))

    # id 1 keeps the genre tag it arrived with; id 3 keeps "knn"
    assert [(c["id"], c.get("via")) for c in st.candidates] == [
        (1, "genre"), (3, "knn"), (9, None), (2, None)]
    assert st.seen_ids == {1, 3, 9, 2}


def test_seeds_never_enter_their_own_pool():
    st = _pooled([[[_row(155), _row(27205), _row(5)]], [[]], [[]], [[]]],
                 tmdb_ids=(155, 27205))

    assert [c["id"] for c in st.candidates] == [5]
    assert st.seen_ids == {5}


def test_the_knn_cosine_is_harvested_per_seed_and_only_when_it_is_nonzero():
    st = _pooled([
        [[], []],
        [[_row(3, knn_similarity=0.8), _row(4, knn_similarity=0.0),
          _row(5, knn_similarity=None)],
         [_row(6)]],
        [[], []],
        [[], []],
    ], seeds=(155, 27205))

    assert st.seed_sim_by_seed == {155: {3: 0.8}}


def test_a_failed_lookup_is_a_channel_run_that_contributed_nothing():
    metrics.reset()
    err = RuntimeError("no vector")

    _pooled([[[], []], [err, [_row(3)]], [[], []], [[], []]], seeds=(155, 27205))

    assert metrics.snapshot()["channels"]["KNN"] == {
        "coverage": 0.5, "contributed": 1, "total": 2}
