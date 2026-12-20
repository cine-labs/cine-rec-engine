"""Running layer hooks: what a layer sees, how long it gets, and what
happens when it fails.

Three objects.

- `ReadOnlyPool` is the database as a layer sees it on the request path:
  the read methods of an asyncpg pool, each statement its own read-only
  transaction with a statement timeout — a layer cannot write during a
  request, not even by mistake. A build job gets the real pool instead.
- `LayerRuntime` lives with the registry: the budgets, and one circuit
  breaker per layer and hook.
- `LayerRun` is one request: the clock its hooks share, and whether the
  answer is degraded — a layer failed, timed out, or was skipped.

Every hook goes through `call` or `call_sync`, and the rules are the same
for all of them (RFC §9):

- an open breaker or an exhausted budget skips the hook before it runs;
- an async hook runs under `asyncio.wait_for`; a synchronous one with
  `offload=True` runs in a worker thread under it and a late result is
  discarded; without offload its time is measured after the fact, and an
  overrun zeroes the output;
- a failure returns the caller's neutral value, is logged, is counted per
  layer and hook, and marks the answer degraded. It never raises into the
  request.

With no layer enabled none of this is reached.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

from loguru import logger

from .. import metrics as _metrics
from .. import tables as _tables
from .api import LayerContext
from .config import LayerSettings

if TYPE_CHECKING:  # pragma: no cover — typing only; registry imports this module
    from .registry import BoundLayer

__all__ = [
    "BREAKER_FAILURES_IN_A_ROW",
    "BREAKER_MIN_CALLS",
    "BREAKER_OPEN_S",
    "DEFAULT_REQUEST_BUDGET_MS",
    "ENV_BUDGET_MS",
    "HOOK_BUDGET_MS",
    "LayerContext",
    "LayerRun",
    "LayerRuntime",
    "LayerValueError",
    "ReadOnlyPool",
    "json_safe",
]

ENV_BUDGET_MS = "CINE_REC_LAYERS_BUDGET_MS"

#: Per hook, in milliseconds. A layer's `timeout_ms` in the config file
#: replaces all of them for that layer — a heavy layer gets a bigger budget.
HOOK_BUDGET_MS: Dict[str, float] = {
    "channel": 30.0,
    "enricher": 20.0,
    "features": 10.0,
    "reranker": 5.0,
    "describe": 5.0,  # a why-text for one feature of one pair
}
#: Everything the layers may take together, per request.
DEFAULT_REQUEST_BUDGET_MS = 40.0

#: A hook is switched off for `BREAKER_OPEN_S` after this many failures in
#: a row, or once more than a fifth of `BREAKER_MIN_CALLS` calls failed
#: inside `BREAKER_WINDOW_S`.
BREAKER_FAILURES_IN_A_ROW = 5
BREAKER_MIN_CALLS = 20
BREAKER_WINDOW_S = 300.0
BREAKER_OPEN_S = 300.0
_BREAKER_FAILURE_SHARE = 0.20
_WINDOW_CAP = 200  # the window keeps at most this many calls

_UNSET = object()


class LayerValueError(ValueError):
    """A layer returned something the engine cannot use: a wrong shape, or
    a value that is not JSON."""


def json_safe(value: Any, where: str = "value") -> Any:
    """Check that a layer's output is JSON, and return it in JSON's own
    types (a tuple becomes a list). Anything else — a set, a datetime, an
    object, a NaN, a non-string key — is a `LayerValueError` that names the
    place. The cache is JSON: a value that silently became a string there
    would come back as something else, so it is refused here instead."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LayerValueError(f"{where}: {value} is not a JSON number")
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(item, f"{where}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LayerValueError(f"{where}: key {key!r} is not a string")
            out[key] = json_safe(item, f"{where}.{key}")
        return out
    raise LayerValueError(f"{where}: {type(value).__name__} is not JSON")


def env_request_budget_ms() -> float:
    """`CINE_REC_LAYERS_BUDGET_MS`, read when the registry is built. A
    malformed value is named and raised: a config typo fails at startup,
    not inside a request."""
    raw = os.environ.get(ENV_BUDGET_MS, "").strip()
    if not raw:
        return DEFAULT_REQUEST_BUDGET_MS
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{ENV_BUDGET_MS}={raw!r}: expected a number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{ENV_BUDGET_MS}={raw!r}: expected a positive number")
    return value


# ---------------------------------------------------------------------------
# The database, read-only
# ---------------------------------------------------------------------------


class _ReadOnlyConn:
    """What `async with ctx.pool.acquire() as conn` yields: the same three
    read methods, nothing else."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "ReadOnlyPool") -> None:
        self._owner = owner

    async def fetch(self, query: str, *args: Any, timeout: Optional[float] = None) -> list:
        return await self._owner.fetch(query, *args, timeout=timeout)

    async def fetchrow(
        self, query: str, *args: Any, timeout: Optional[float] = None
    ) -> Optional[dict]:
        return await self._owner.fetchrow(query, *args, timeout=timeout)

    async def fetchval(self, query: str, *args: Any, timeout: Optional[float] = None) -> Any:
        return await self._owner.fetchval(query, *args, timeout=timeout)

    async def execute(self, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("a layer cannot write during a request (READ ONLY)")


class _Lease:
    __slots__ = ("_owner",)

    def __init__(self, owner: "ReadOnlyPool") -> None:
        self._owner = owner

    async def __aenter__(self) -> _ReadOnlyConn:
        return _ReadOnlyConn(self._owner)

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class ReadOnlyPool:
    """The database as a layer sees it on the request path.

    `fetch`, `fetchrow` and `fetchval` behave like an asyncpg pool's, with
    three differences: every statement is its own READ ONLY transaction, so
    a write is refused by the server; `statement_timeout` is the hook's
    budget, so a slow query ends with the hook; and with a `db_role` each
    statement runs `SET LOCAL ROLE` first, so the role's grants are all the
    layer has. Rows come back as dicts.

    `acquire()` hands out a connection with the same three methods — for
    layer code written against a connection rather than a pool.
    """

    __slots__ = ("_pool", "_role", "_timeout_ms")

    def __init__(self, pool: Any, role: Optional[str], timeout_s: float) -> None:
        self._pool = pool
        self._role = role
        self._timeout_ms = max(1, math.ceil(timeout_s * 1000))

    def acquire(self) -> _Lease:
        return _Lease(self)

    async def _query(self, method: str, query: str, args: tuple, timeout: Optional[float]) -> Any:
        kwargs = {} if timeout is None else {"timeout": timeout}
        # A layer's own table reaches its SQL as {t_<layer>__<table>},
        # resolved here like every engine statement's.
        statement = _tables.resolve(query)
        async with self._pool.acquire() as conn:
            async with conn.transaction(readonly=True):
                # LOCAL: both settings end with the transaction.
                settings = f"SET LOCAL statement_timeout = {self._timeout_ms}"
                if self._role:
                    settings += f"; SET LOCAL ROLE {self._role}"
                await conn.execute(settings)
                return await getattr(conn, method)(statement, *args, **kwargs)

    async def fetch(self, query: str, *args: Any, timeout: Optional[float] = None) -> list:
        rows = await self._query("fetch", query, args, timeout)
        return [row if isinstance(row, dict) else dict(row) for row in rows]

    async def fetchrow(
        self, query: str, *args: Any, timeout: Optional[float] = None
    ) -> Optional[dict]:
        row = await self._query("fetchrow", query, args, timeout)
        return None if row is None else (row if isinstance(row, dict) else dict(row))

    async def fetchval(self, query: str, *args: Any, timeout: Optional[float] = None) -> Any:
        return await self._query("fetchval", query, args, timeout)


# ---------------------------------------------------------------------------
# Budgets and breakers
# ---------------------------------------------------------------------------


class _Breaker:
    """One hook's health: failures in a row, and the share of failures in
    the last five minutes. Closed (None), open (since `opened_at`), or on a
    trial — the first call after the open period; a failed trial reopens
    it, a successful one closes it."""

    __slots__ = ("in_a_row", "window", "opened_at")

    def __init__(self) -> None:
        self.in_a_row = 0
        self.window: Deque[Tuple[float, bool]] = deque()
        self.opened_at: Optional[float] = None

    def is_open(self, now: float) -> bool:
        return self.opened_at is not None and now - self.opened_at < BREAKER_OPEN_S

    def allow(self, now: float) -> bool:
        if self.opened_at is None:
            return True
        if now - self.opened_at < BREAKER_OPEN_S:
            return False
        self.opened_at = now  # the trial starts; calls during it are refused
        return True

    def record(self, ok: bool, now: float) -> None:
        self.window.append((now, ok))
        while self.window and (now - self.window[0][0] > BREAKER_WINDOW_S
                               or len(self.window) > _WINDOW_CAP):
            self.window.popleft()
        if ok:
            self.in_a_row = 0
            self.opened_at = None
            return
        self.in_a_row += 1
        failed = sum(1 for _, call_ok in self.window if not call_ok)
        tripped = self.in_a_row >= BREAKER_FAILURES_IN_A_ROW or (
            len(self.window) >= BREAKER_MIN_CALLS
            and failed > _BREAKER_FAILURE_SHARE * len(self.window)
        )
        if tripped and self.opened_at is None:
            self.opened_at = now


class LayerRuntime:
    """The budgets and the breakers of one registry."""

    def __init__(self, request_budget_ms: float = DEFAULT_REQUEST_BUDGET_MS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.request_budget_ms = request_budget_ms
        self.clock = clock
        self._breakers: Dict[Tuple[str, str], _Breaker] = {}

    def budget_ms(self, settings: LayerSettings, kind: str) -> float:
        """One hook's budget: the layer's `timeout_ms`, else the kind's default."""
        return settings.timeout_ms or HOOK_BUDGET_MS[kind]

    def run(self, pool: Any, req: Any, cache: Any = None) -> "LayerRun":
        """The per-request state the hooks of one call share."""
        return LayerRun(self, pool, req, cache)

    def open_circuits(self) -> Tuple[Tuple[str, str], ...]:
        """`(layer, hook)` for every hook that is switched off right now."""
        now = self.clock()
        return tuple(key for key, breaker in self._breakers.items() if breaker.is_open(now))

    def _admit(self, key: Tuple[str, str]) -> bool:
        return self._breakers.setdefault(key, _Breaker()).allow(self.clock())

    def _record(self, key: Tuple[str, str], outcome: str, elapsed_ms: float) -> None:
        _metrics.observe_layer(key[0], key[1], outcome, elapsed_ms)
        if outcome == "budget" or outcome == "open":
            return  # the hook did not run: neither a success nor a failure
        self._breakers.setdefault(key, _Breaker()).record(outcome == "ok", self.clock())


# ---------------------------------------------------------------------------
# One request
# ---------------------------------------------------------------------------


class LayerRun:
    """One request's layer state: what its hooks have taken of the request's
    budget, and whether the answer is degraded. Only a hook's own time
    counts: the core's work between two hooks is not the layers', and a
    cache hit or a request without layer work pays nothing."""

    __slots__ = ("_rt", "_pool", "_req", "_cache", "spent", "_public", "degraded",
                 "failures")

    def __init__(self, runtime: LayerRuntime, pool: Any, req: Any, cache: Any = None) -> None:
        self._rt = runtime
        self._pool = pool
        self._req = req
        self._cache = cache
        self.spent = 0.0  # seconds the hooks have taken of the request's budget
        self._public: Any = _UNSET
        self.degraded = False
        self.failures: List[str] = []  # "<layer>/<hook>: <outcome>"

    # -- what a hook sees ---------------------------------------------------

    def request_for(self, bound: "BoundLayer") -> Any:
        """The request a layer may see. One that did not declare
        `reads_user_data` gets a copy without the user: no `user_id`, no
        `exclude`, no `user_context`, and not the outside candidates a
        user-vector query produced."""
        if getattr(bound.layer, "reads_user_data", False):
            return self._req
        if self._public is _UNSET:
            self._public = replace(self._req, user_id=None, exclude=None, user_context=None,
                                   extra_candidates=None, extra_factory=None)
        return self._public

    def context(self, bound: "BoundLayer", timeout_s: float) -> LayerContext:
        """The context for one hook call, with `timeout_s` of budget left."""
        pool = ReadOnlyPool(self._pool, bound.settings.db_role, timeout_s)
        return LayerContext(
            pool=pool,
            request=self.request_for(bound),
            config=bound.settings.config,
            cache=self._cache,
            deadline=self._rt.clock() + timeout_s,
            table=_tables.name,
            fetch=pool.fetch,
        )

    # -- running hooks ------------------------------------------------------

    def _deadline(self, settings: LayerSettings, kind: str) -> Optional[float]:
        """When the hook must finish: its own budget, capped by what is left
        of the request's. None when nothing is left."""
        left = self._rt.request_budget_ms / 1000.0 - self.spent
        if left <= 0:
            return None
        return self._rt.clock() + min(self._rt.budget_ms(settings, kind) / 1000.0, left)

    def _enter(self, bound: "BoundLayer", hook: str, kind: str) -> Optional[float]:
        """The deadline for one hook, or None when it must not run at all —
        an open breaker, or nothing left of the request's budget."""
        key = (bound.name, hook)
        if not self._rt._admit(key):
            self._rt._record(key, "open", 0.0)  # counted; the breaker stays as it is
            self._note(bound.name, hook, "open")
            return None
        deadline = self._deadline(bound.settings, kind)
        if deadline is None:
            self._rt._record(key, "budget", 0.0)
            self._note(bound.name, hook, "budget")
        return deadline

    async def call(self, bound: "BoundLayer", hook: str, kind: str,
                   fn: Callable[..., Awaitable[Any]], *args: Any,
                   default: Any = None, check: Optional[Callable[[Any], Any]] = None,
                   with_context: bool = False) -> Any:
        """Run an async hook under its budget: returns what it returned,
        through `check`, or `default` when it failed or was skipped. With
        `with_context` the hook's first argument is a `LayerContext` whose
        deadline and statement timeout are what is left of the budget."""
        deadline = self._enter(bound, hook, kind)
        if deadline is None:
            return default
        key = (bound.name, hook)
        started = time.perf_counter()
        clocked = self._rt.clock()

        def elapsed() -> float:
            return (time.perf_counter() - started) * 1000

        def record(outcome: str) -> None:
            self._rt._record(key, outcome, elapsed())
            self.spent += max(self._rt.clock() - clocked, 0.0)

        outcome: str = "ok"
        error: Any = None  # what the hook raised, when it did
        try:
            timeout = max(deadline - self._rt.clock(), 0.0)
            if with_context:
                args = (self.context(bound, timeout),) + args
            value = await asyncio.wait_for(fn(*args), timeout=timeout)
            value = value if check is None else check(value)
        except asyncio.CancelledError:
            raise  # the request itself was cancelled: not the layer's doing
        except LayerValueError as e:
            outcome, error = "shape", e
        except asyncio.TimeoutError as e:
            # Past the deadline, wait_for gave up on the hook. Before it,
            # the hook raised a timeout of its own.
            outcome = "timeout" if self._rt.clock() > deadline else "error"
            error = None if outcome == "timeout" else e
        except Exception as e:  # noqa: BLE001 — a failing hook only switches itself off
            outcome, error = "error", e
        record(outcome)
        if outcome != "ok":
            self._note(bound.name, hook, outcome, error)
            return default
        return value

    async def call_sync(self, bound: "BoundLayer", hook: str, kind: str,
                        fn: Callable[..., Any], *args: Any, default: Any = None,
                        check: Optional[Callable[[Any], Any]] = None,
                        offload: bool = False, with_context: bool = False) -> Any:
        """Run a synchronous hook (`compute_batch`, `rerank`). It cannot be
        interrupted: with `offload` it runs in a worker thread under its
        budget and a late result is discarded; without it, the budget is
        measured after the fact and an overrun zeroes the output. With
        `with_context` the hook's first argument is a `LayerContext`
        whose deadline and statement timeout are what is left of the
        budget."""
        deadline = self._enter(bound, hook, kind)
        if deadline is None:
            return default
        key = (bound.name, hook)
        started = time.perf_counter()
        clocked = self._rt.clock()

        def elapsed() -> float:
            return (time.perf_counter() - started) * 1000

        def record(outcome: str) -> None:
            self._rt._record(key, outcome, elapsed())
            self.spent += max(self._rt.clock() - clocked, 0.0)

        try:
            if with_context:
                args = (self.context(bound, max(deadline - self._rt.clock(), 0.0)),) + args
            if offload:
                timeout = max(deadline - self._rt.clock(), 0.0)
                value = await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=timeout)
            else:
                value = fn(*args)
            value = value if check is None else check(value)
        except asyncio.CancelledError:
            raise
        except LayerValueError as e:
            record("shape")
            self._note(bound.name, hook, "shape", e)
            return default
        except asyncio.TimeoutError as e:
            # A sync hook has no timeout of its own unless offloaded: past
            # the deadline the thread was given up on, before it the hook
            # raised one.
            outcome = "timeout" if offload or self._rt.clock() > deadline else "error"
            record(outcome)
            self._note(bound.name, hook, outcome, None if outcome == "timeout" else e)
            return default
        except Exception as e:  # noqa: BLE001 — a failing hook only switches itself off
            record("error")
            self._note(bound.name, hook, "error", e)
            return default
        if self._rt.clock() > deadline:
            record("overrun")
            self._note(bound.name, hook, "overrun")
            return default
        record("ok")
        return value

    def fail(self, bound: "BoundLayer", hook: str, outcome: str, detail: Any = None) -> None:
        """Record a failure a stage found after the hook returned — a
        Reranker that added a row, for example."""
        self._rt._record((bound.name, hook), outcome, 0.0)
        self._note(bound.name, hook, outcome, detail)

    def _note(self, name: str, hook: str, outcome: str, error: Any = None) -> None:
        self.degraded = True
        self.failures.append(f"{name}/{hook}: {outcome}")
        if outcome in ("budget", "open"):
            logger.debug(f"layers: {name} {hook} skipped ({outcome})")
        else:
            logger.warning(f"layers: {name} {hook} {outcome}: {error!r}")

    def __repr__(self) -> str:  # for the request log line
        return f"<LayerRun degraded={self.degraded} {self.failures}>"


