"""The build jobs of a layer (RFC §7): the work that fills its tables,
run off the request path by `cine-rec layers build`.

`Layer.jobs()` returns `Job`s — a `name`, `run(pool, since, config)` and
the jobs it `depends_on`. This module runs them in dependency order and
keeps every run in `cine_rec_layer_jobs`, one row per run.

`since` is what makes a run incremental: the start of the job's own last
successful run, which the job takes as the watermark of what it has
already seen (the catalog's `updated_at`, typically). A start and not an
end, so rows that changed while the job ran are seen again. `None` for a
job that never succeeded and on a full build. What a job depends on does
not move it: those run first in the same build, and a job's own last
start already covers everything it has not seen.

A job that fails stops the build there — what depends on it would be
built on nothing — and each run is recorded as it ends, successful or
not. Scheduling is not here: a timer, or `ingest refresh`, calls the
command.
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import asyncpg
from loguru import logger

__all__ = [
    "JOBS_TABLE",
    "JobRun",
    "last_success",
    "order_of",
    "run",
    "since_for",
]

#: Every run of every layer's jobs: (layer, job, started_at, finished_at,
#: ok, detail). The latest successful `started_at` of a job is its `since`.
JOBS_TABLE = "cine_rec_layer_jobs"

_JOBS_SQL = f"""
    CREATE TABLE IF NOT EXISTS {JOBS_TABLE} (
        layer       text        NOT NULL,
        job         text        NOT NULL,
        started_at  timestamptz NOT NULL,
        finished_at timestamptz NOT NULL,
        ok          boolean     NOT NULL,
        detail      text,
        PRIMARY KEY (layer, job, started_at)
    )
"""
# One lock per layer, so two builds of the same layer cannot overlap and
# hand out the same watermark twice. Session scoped: taken and given back
# on the connection that does the work.
_LOCK = "SELECT pg_advisory_lock(hashtext($1))"
_UNLOCK = "SELECT pg_advisory_unlock(hashtext($1))"

#: What of a job's report (or its error) is kept, at most.
_DETAIL_MAX = 4000


class JobRun(NamedTuple):
    name: str
    ok: bool
    since: Optional[datetime]   # the watermark the job was given
    seconds: float
    detail: str                 # what it reported, or what it raised


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _detail(value: Any) -> str:
    try:
        text = json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= _DETAIL_MAX else text[:_DETAIL_MAX - 3] + "..."


def _name(job: Any) -> str:
    return str(getattr(job, "name", ""))


def _needs(job: Any) -> Set[str]:
    return {str(d) for d in (getattr(job, "depends_on", ()) or ())}


def order_of(layer: Any) -> Tuple[Any, ...]:
    """A layer's jobs in the order they run: each as soon as everything it
    depends on has its place, scanning the declared order again and again
    — so a layer's own order shows through wherever the dependencies
    leave a choice. The registry has already refused a cycle, a missing
    dependency and a name used twice."""
    hook = getattr(layer, "jobs", None)
    remaining = list(() if hook is None else (hook() or ()))
    order: List[Any] = []
    done: Set[str] = set()
    while remaining:
        nxt = next((job for job in remaining if _needs(job) <= done), None)
        if nxt is None:  # unreachable for a validated layer
            break
        order.append(nxt)
        done.add(_name(nxt))
        remaining.remove(nxt)
    return tuple(order)


async def ensure_table(pool: Any) -> None:
    async with pool.acquire() as conn:
        await conn.execute(_JOBS_SQL)


async def _last_start(conn: Any, layer: str, job: str) -> Optional[datetime]:
    return await conn.fetchval(
        f"SELECT max(started_at) FROM {JOBS_TABLE} WHERE layer = $1 AND job = $2 AND ok",
        layer, job)


async def last_success(pool: Any, layer: str, job: str) -> Optional[datetime]:
    """When the job's last successful run started; None when there was
    none — or no table yet to remember one in."""
    async with pool.acquire() as conn:
        try:
            return await _last_start(conn, layer, job)
        except asyncpg.UndefinedTableError:
            return None


async def since_for(pool: Any, layer: str, job: str, *, full: bool = False) -> Optional[datetime]:
    """The watermark a job runs with: None on a full build, else the start
    of its own last successful run."""
    return None if full else await last_success(pool, layer, job)


async def run(pool: Any, bound: Any, *, full: bool = False,
              only: Optional[Sequence[str]] = None) -> List[JobRun]:
    """Run a loaded layer's jobs in dependency order and record each run.

    `bound` is the registry's `BoundLayer`: the layer, and the `config`
    the layers config file gives it. `only` keeps the named jobs; their
    dependencies are not run again, they count as they stand. Returns a
    `JobRun` per job, in order — the failed one last, when there is one.
    A job's own failure is recorded, never raised; what makes the record
    itself impossible is."""
    layer = bound.layer
    name = str(layer.name)
    jobs = order_of(layer)
    if only:
        jobs = tuple(job for job in jobs if _name(job) in set(only))
    settings = getattr(bound, "settings", None)
    config: Dict[str, Any] = dict(getattr(settings, "config", None) or {})
    await ensure_table(pool)
    async with pool.acquire() as conn:
        await conn.execute(_LOCK, name)
        try:
            runs: List[JobRun] = []
            for job in jobs:
                job_name = _name(job)
                since = None if full else await _last_start(conn, name, job_name)
                started = _now()
                ok, report = True, None
                try:
                    report = job.run(pool, since, config)
                    if inspect.isawaitable(report):
                        report = await report
                except Exception as e:  # noqa: BLE001 — recorded, and the build stops there
                    ok, report = False, repr(e)
                finished = _now()
                # A report is kept as JSON; an error as the text it raised,
                # readable as it is in the record and on the command's line.
                detail = _detail(report) if ok else report[:_DETAIL_MAX]
                await conn.execute(
                    f"INSERT INTO {JOBS_TABLE}"
                    " (layer, job, started_at, finished_at, ok, detail)"
                    " VALUES ($1, $2, $3, $4, $5, $6)",
                    name, job_name, started, finished, ok, detail)
                spent = (finished - started).total_seconds()
                runs.append(JobRun(job_name, ok, since, spent, detail))
                if ok:
                    logger.info(f"layers: {name}.{job_name} built in {spent:.1f}s"
                                + (f" (since {since.isoformat()})" if since else " (full)"))
                else:
                    logger.warning(f"layers: {name}.{job_name} failed: {detail}")
                    break  # what depends on it would be built on nothing
            return runs
        finally:
            await conn.execute(_UNLOCK, name)
