"""Stage 3, the catalog half — the seeds: their info rows and their
cinematic tags. The TMDB sync that runs between the two stays on the
shim (`_dispatch_seed_sync`): tests replace it there."""

from __future__ import annotations

import asyncio
from typing import List, Optional

import asyncpg
from loguru import logger

from ..queries import cinematic_lookup, fetch_cinematic_tags, get_movie_info_batch
from .state import SimilarState, media_key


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
        # Group the ids by media_type so each group is a single query. The
        # answers stay apart: a movie and a series can share an id.
        groups: dict[Optional[str], list[int]] = {}
        for sid, mt in req.seeds:
            groups.setdefault(mt or None, []).append(sid)
        answers = await asyncio.gather(*(
            get_movie_info_batch(svc.pool, ids, media_type=mt)
            for mt, ids in groups.items()))
        found = dict(zip(groups, answers))
        seed_infos = [found[mt or None][sid] for sid, mt in req.seeds
                      if sid in found[mt or None]]
    if not seed_infos:
        logger.warning(f"Recommendation: none of {tmdb_ids} found")
        return False
    st.seed_infos = seed_infos
    return True


async def attach_seed_cinematic(svc, seed_infos: List[dict]) -> Optional[Exception]:
    """Tag each seed in place with its narrative structure, pacing and
    emotional arc — what the narrative-match and the mood features read.
    A seed without tags keeps None there: those features score 0. Returns
    the error when the read failed; a missing table or column is no error,
    the tags are optional."""
    try:
        pool = svc.pool
        assert pool is not None  # initialize() ran — caller contract
        async with pool.acquire() as conn:
            tags_of = cinematic_lookup(await fetch_cinematic_tags(
                conn,
                [s["id"] for s in seed_infos],
                [s["media_type"] for s in seed_infos],
            ))
        for s in seed_infos:
            tags = tags_of(media_key(s))
            s["narrative"] = tags["narrative_complexity"] if tags else None
            s["pacing"] = tags["pacing"] if tags else None
            s["emotional_arc"] = list(tags["emotional_arc"] or []) if tags else []
    except (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError,
            asyncpg.UndefinedObjectError) as e:
        logger.debug(f"seed cinematic fetch skipped: {e}")
    except Exception as e:  # noqa: BLE001 — the caller marks the answer
        return e
    return None
