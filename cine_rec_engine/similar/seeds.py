"""Stage 3, the catalog half — the seeds: their info rows and their
cinematic tags. The TMDB sync that runs between the two stays on the
shim (`_dispatch_seed_sync`): tests replace it there."""

from __future__ import annotations

import asyncio
from typing import List

from loguru import logger

from .. import db
from ..queries import get_movie_info_batch
from .state import SimilarState


async def load_seed_infos(svc, st: SimilarState) -> bool:
    """Fill `st.seed_infos` from the catalog, in request order — one
    batch query per medium instead of one round trip per seed.

    False, and a warning, when none of the seeds is known.

    A `seed_info_override` is a VIRTUAL seed: an already-shaped info dict
    for the first tmdb_id, supplied by callers whose seed isn't in
    tmdb_media. /by-text builds one from the query text and never writes
    tmdb_media at all.
    """
    req = st.req
    tmdb_ids = req.tmdb_ids
    if req.seed_info_override and tmdb_ids:
        seed_infos = [dict(req.seed_info_override, id=tmdb_ids[0])]
    else:
        if req.seed_media_types:
            # Group IDs by media_type so each group is a single query
            groups: dict[str, list[int]] = {}
            for sid in tmdb_ids:
                mt = req.seed_media_types.get(sid, req.media_type or "")
                groups.setdefault(mt, []).append(sid)
            batch_tasks = [
                get_movie_info_batch(svc.pool, ids, media_type=mt if mt else None)
                for mt, ids in groups.items()
            ]
            batch_results = await asyncio.gather(*batch_tasks)
        else:
            batch_results = [
                await get_movie_info_batch(svc.pool, tmdb_ids, media_type=req.media_type)]

        seed_map: dict[int, dict] = {}
        for br in batch_results:
            seed_map.update(br)
        seed_infos = [seed_map[sid] for sid in tmdb_ids if sid in seed_map]
    if not seed_infos:
        logger.warning(f"Recommendation: none of {tmdb_ids} found")
        return False
    st.seed_infos = seed_infos
    return True


async def attach_seed_cinematic(svc, seed_infos: List[dict]) -> None:
    """Tag each seed in place with its narrative structure, pacing and
    emotional arc — what the narrative-match and the mood features read.
    A seed without tags keeps None there: those features score 0."""
    try:
        pool = svc.pool
        assert pool is not None  # initialize() ran — caller contract
        async with pool.acquire() as conn:
            narr_rows = await db.fetch(conn,
                """
                SELECT media_id, narrative_complexity, pacing, emotional_arc
                FROM {t_tmdb_cinematic}
                WHERE media_id = ANY($1::bigint[])
                """,
                [s["id"] for s in seed_infos],
            )
        narr_map = {r["media_id"]: r["narrative_complexity"] for r in narr_rows}
        pacing_m = {r["media_id"]: r["pacing"] for r in narr_rows}
        arc_m = {r["media_id"]: list(r["emotional_arc"] or []) for r in narr_rows}
        for s in seed_infos:
            s["narrative"] = narr_map.get(s["id"])
            s["pacing"] = pacing_m.get(s["id"])
            s["emotional_arc"] = arc_m.get(s["id"], [])
    except Exception as e:
        logger.debug(f"seed cinematic fetch skipped: {e}")
