"""Stage 4 — recall: the four core channels, run in parallel, and the
merge that folds their rows into one candidate pool.

The merge walks a seed-major × channel-minor matrix in the fixed channel
order, so which row wins a duplicated title — and the `via` tag it
carries — does not depend on which channels batch their query. A title
is (id, media_type): TMDB ids collide across media, and movie 155 and
tv 155 are two candidates."""

from __future__ import annotations

import asyncio
import os
from typing import Any, List, Sequence

from loguru import logger

from .. import metrics as _metrics
from ..config import KNN_CANDIDATES_PER_SEED
from ..layers import hooks as _hooks
from ..queries import (
    generate_candidates,
    generate_director_candidates,
    generate_director_candidates_batch,
    generate_knn_candidates,
    generate_tmdb_rec_candidates,
    generate_tmdb_rec_candidates_batch,
)
from .state import MediaKey, SimilarRequest, SimilarState, media_key, seed_guard


class CoreChannel:
    """One of the engine's own recall channels.

    `fetch` returns one entry per seed — its row list, or the Exception
    its lookup failed with — or a single Exception when the whole
    channel failed; `per_seed` turns that into one entry per seed.
    """

    name: str
    order: int

    async def fetch(self, svc, seeds: List[dict], req: SimilarRequest) -> Sequence[Any]:
        raise NotImplementedError

    @staticmethod
    def per_seed(res: Any, n: int) -> list:
        """A channel's per-seed result list; a stray Exception for the
        whole channel (cancellation) degrades every seed at once — the
        inner gathers otherwise never raise."""
        if isinstance(res, list):
            return res
        return [res] * n


class _GenreChannel(CoreChannel):
    """Classic genre + popularity, one query per seed."""

    name = "genre"
    order = 0

    async def fetch(self, svc, seeds: List[dict], req: SimilarRequest) -> Sequence[Any]:
        return await asyncio.gather(
            *[generate_candidates(
                svc.pool, s["id"], s["genres"], s["media_type"],
                limit=60, allow_cross_media=req.allow_cross_media,
            ) for s in seeds],
            return_exceptions=True)


class _KnnChannel(CoreChannel):
    """pgvector nearest neighbors of the seed's overview embedding."""

    name = "KNN"
    order = 1

    async def fetch(self, svc, seeds: List[dict], req: SimilarRequest) -> Sequence[Any]:
        # Both KNN channels share the same embedding column in every
        # configuration, so when the fine-tuned channel is enabled ONE
        # query per seed (at its looser vote floor) covers both result
        # sets — the strict-floor list is a near-subset of the loose one.
        # Gated by ENABLE_KNN_FINETUNED (default true) for instant revert
        # to the two-channel form.
        knn_ft_enabled = os.getenv("ENABLE_KNN_FINETUNED", "true").lower() != "false"
        # A space on a layer's own table has a query of its own.
        layer_rows = await _hooks.knn(
            svc, seeds, req, KNN_CANDIDATES_PER_SEED, 100 if knn_ft_enabled else None)
        if layer_rows is not None:
            return layer_rows
        return await asyncio.gather(
            *[generate_knn_candidates(
                svc.pool, s["id"], s["media_type"],
                limit=KNN_CANDIDATES_PER_SEED,
                allow_cross_media=req.allow_cross_media,
                emb_column=req.emb_column,
                vote_floor=100 if knn_ft_enabled else None,
            ) for s in seeds],
            return_exceptions=True)


class _TmdbRecsChannel(CoreChannel):
    """The synced behavioral graph: "people also liked"."""

    name = "TMDB-recs"
    order = 2

    async def fetch(self, svc, seeds: List[dict], req: SimilarRequest) -> Sequence[Any]:
        """One query for every seed's TMDB recs, or the per-seed channel
        when the batch fails (each seed then degrades alone, exactly
        like the pre-batch fan-out)."""
        try:
            return await generate_tmdb_rec_candidates_batch(
                svc.pool, [(s["id"], s["media_type"]) for s in seeds])
        except Exception as e:
            logger.debug(
                f"Recommendation: TMDB-recs batch failed, retrying per seed: {e}")
            return await asyncio.gather(
                *[generate_tmdb_rec_candidates(svc.pool, s["id"], s["media_type"])
                  for s in seeds],
                return_exceptions=True)


class _DirectorChannel(CoreChannel):
    """The seed director's other works — auteur DNA."""

    name = "director"
    order = 3

    async def fetch(self, svc, seeds: List[dict], req: SimilarRequest) -> Sequence[Any]:
        """Same contract as the TMDB-recs channel: one query for all
        seeds, per-seed fallback when the batch fails."""
        try:
            return await generate_director_candidates_batch(
                svc.pool, [(s["id"], s["media_type"]) for s in seeds])
        except Exception as e:
            logger.debug(
                f"Recommendation: director batch failed, retrying per seed: {e}")
            return await asyncio.gather(
                *[generate_director_candidates(svc.pool, s["id"], s["media_type"])
                  for s in seeds],
                return_exceptions=True)


# The merge order below: it decides who wins a duplicated title.
CORE_CHANNELS: tuple = tuple(
    sorted((_GenreChannel(), _KnnChannel(), _TmdbRecsChannel(), _DirectorChannel()),
           key=lambda ch: ch.order))


async def recall_pool(svc, st: SimilarState) -> None:
    """Run every channel for every seed and leave the result on
    `st.channel_rows[channel][seed]`.

    Channels with a batched form run ONE query for all seeds. A failure
    arrives as an Exception in the matrix; `assemble_pool` goes on
    without it and marks the answer degraded."""
    seeds = st.seed_infos
    tasks = [asyncio.ensure_future(ch.fetch(svc, seeds, st.req)) for ch in CORE_CHANNELS]
    rows = await asyncio.gather(*tasks, return_exceptions=True)
    st.channel_rows = [ch.per_seed(res, len(seeds)) for ch, res in zip(CORE_CHANNELS, rows)]
    st.channel_names = tuple(ch.name for ch in CORE_CHANNELS)


def assemble_pool(st: SimilarState) -> None:
    """Fold the channels' rows into `st.candidates`, and harvest the
    cosine the KNN ranking already computed into `st.seed_sim_by_seed`
    (no need to redo it per pair).

    One row per (id, media_type), the first the walk meets; the seeds'
    own titles (`seed_guard`) never enter."""
    guarded = seed_guard(st.req)
    seen_keys: set = set()
    candidates: List[dict] = []
    knn_sim_by_seed: dict[MediaKey, dict[MediaKey, float]] = {}
    failures: dict[str, list] = {}  # channel -> its seeds' errors
    for si, seed in enumerate(st.seed_infos):
        for channel, rows_per_seed in zip(st.channel_names, st.channel_rows):
            res = rows_per_seed[si]
            if isinstance(res, BaseException):
                failures.setdefault(channel, []).append(res)
                _metrics.observe_channel(channel, 0)
                continue
            _metrics.observe_channel(channel, len(res))
            if channel == "KNN" and res:
                sims = {media_key(c): c["knn_similarity"]
                        for c in res if c.get("knn_similarity")}
                if sims:
                    knn_sim_by_seed[media_key(seed)] = sims
            for c in res:
                key = media_key(c)
                if key not in seen_keys and key not in guarded:
                    seen_keys.add(key)
                    candidates.append(c)
    for channel, errors in failures.items():
        st.mark_degraded(f"{channel} recall failed for {len(errors)} of"
                         f" {len(st.seed_infos)} seeds: {errors[0]!r}")
    st.candidates = candidates
    st.seen_keys = seen_keys
    st.seed_sim_by_seed = knn_sim_by_seed
