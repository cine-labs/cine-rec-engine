"""The per-user pass — one function for the cache-hit path and the
compute path — and the prefetch it waits on.

The service's own passes have their tests elsewhere; what is checked
here is which pass runs, in what order, with what.
"""

from __future__ import annotations

import pytest

from cine_rec_engine import find_similar as fs
from cine_rec_engine.similar import personalize as stage
from cine_rec_engine.similar.resolve import resolve_request

ROWS = [{"tmdb_id": i, "media_type": "movie", "score": 1.0 - i * 0.01} for i in range(1, 9)]


class _Svc:
    """Records the passes it is asked for and answers with its input."""

    def __init__(self) -> None:
        self.calls: list = []

    async def _merged_exclusions(self, exclude, user_id):
        self.calls.append(["merged", sorted(exclude), user_id])
        return {"watched"}

    async def _seed_saga_blocked(self, seed_ids):
        self.calls.append(["blocked", sorted(seed_ids)])
        return {"blocked"}

    async def _apply_user_filters(self, results, exclude, seed_ids, blocked=None):
        self.calls.append(["filters", sorted(exclude), sorted(seed_ids), sorted(blocked or ())])
        return results

    async def _apply_user_tilt(self, results, user_id, model_key, context=None):
        self.calls.append(["tilt", user_id, model_key, dict(context or {})])
        return results

    async def _apply_exploration(self, results, user_id, movie_ratio, limit, share, tilt_ctx):
        self.calls.append(["explore", limit, share, sorted(tilt_ctx.get("affinities") or {})])
        return results[: limit - 2]


def _passes(svc: _Svc) -> list:
    return [call[0] for call in svc.calls]


async def test_without_a_user_context_only_the_cut_runs():
    svc = _Svc()
    req = resolve_request(155, limit=4)
    out = await stage.personalize(svc, req, {}, ROWS, 1.0, from_cache=False)
    assert [r["tmdb_id"] for r in out] == [1, 2, 3, 4]
    assert svc.calls == []


async def test_the_pass_runs_as_filters_then_tilt_then_the_cut():
    svc = _Svc()
    req = resolve_request(155, limit=4, user_id=7, exclude=set(), user_context={})
    prefetch = stage.start_user_prefetch(svc, req)
    assert set(prefetch) == {"merged", "blocked"}

    out = await stage.personalize(svc, req, prefetch, ROWS, 1.0, from_cache=False)

    assert _passes(svc) == ["merged", "blocked", "filters", "tilt"]
    assert svc.calls[2] == ["filters", ["watched"], [155], ["blocked"]]
    assert svc.calls[3] == ["tilt", 7, None, {}]
    assert len(out) == 4


async def test_a_context_exclusion_set_skips_the_lookup_and_joins_the_request_set():
    svc = _Svc()
    req = resolve_request(155, limit=4, user_id=7, exclude={(9, "movie")},
                          user_context={"exclusions": {(8, "movie")}})
    prefetch = stage.start_user_prefetch(svc, req)
    assert set(prefetch) == {"blocked"}  # nothing to merge from the history

    await stage.personalize(svc, req, prefetch, ROWS, 1.0, from_cache=False)

    assert _passes(svc) == ["blocked", "filters", "tilt"]
    assert svc.calls[1][1] == [(8, "movie"), (9, "movie")]


def test_nothing_is_started_without_an_exclusion_set():
    assert stage.start_user_prefetch(_Svc(), resolve_request(155, user_id=7)) == {}


async def test_exploration_needs_a_user_a_budget_and_affinities():
    affinities = {"affinities": {3: 0.9}}
    cases = {
        "no user": dict(user_context=affinities, explore=0.2),
        "no budget": dict(user_id=7, user_context=affinities, explore=0.0),
        "no affinities": dict(user_id=7, user_context={}, explore=0.2),
        "all three": dict(user_id=7, user_context=affinities, explore=0.2),
    }
    for name, kwargs in cases.items():
        svc = _Svc()
        req = resolve_request(155, limit=6, exclude=set(), **kwargs)
        prefetch = stage.start_user_prefetch(svc, req)

        out = await stage.personalize(svc, req, prefetch, ROWS, 1.0, from_cache=False)

        explores = [call for call in svc.calls if call[0] == "explore"]
        assert len(explores) == (1 if name == "all three" else 0), name
        assert len(out) == (4 if name == "all three" else 6), name


@pytest.mark.parametrize("from_cache, explores", [(True, 1), (False, 0)])
async def test_without_an_exclusion_set_the_paths_differ_in_what_the_exploration_sees(
        from_cache, explores):
    """The one difference between the two paths: on a hit the exploration
    reads the caller's context, on the compute path it reads nothing."""
    svc = _Svc()
    req = resolve_request(155, limit=6, user_id=7,
                          user_context={"affinities": {3: 0.9}}, explore=0.2)

    await stage.personalize(svc, req, {}, ROWS, 1.0, from_cache=from_cache)

    # no filter and no tilt either way: they need the exclusion set
    assert _passes(svc) == ["explore"] * explores


async def test_noise_runs_after_the_cut_and_leaves_rounded_scores(monkeypatch):
    import random as _random

    cut_sizes: list = []
    real_noise = fs._apply_noise

    def noise(items, randomness):
        cut_sizes.append(len(items))
        return real_noise(items, randomness)

    monkeypatch.setattr(fs, "_apply_noise", noise)
    _random.seed(1)
    req = resolve_request(155, limit=4, randomness=0.5)

    out = await stage.personalize(_Svc(), req, {}, ROWS, 1.0, from_cache=False)

    assert cut_sizes == [4]  # the cut list, not the whole pool
    assert all(r["score"] == round(r["score"], 3) for r in out)


async def test_the_cut_and_the_noise_are_looked_up_at_call_time(monkeypatch):
    """The names live on the find_similar module; a replacement there is
    what the stage runs."""
    monkeypatch.setattr(fs, "_balance_by_media_type", lambda rows, ratio, limit: rows[-2:])
    monkeypatch.setattr(fs, "_apply_noise", lambda items, randomness: items[:1])
    req = resolve_request(155, limit=4, randomness=0.1)

    out = await stage.personalize(_Svc(), req, {}, ROWS, 1.0, from_cache=False)

    assert [r["tmdb_id"] for r in out] == [7]
