"""A layer that runs somewhere else: `RemoteLayer` turns an HTTP endpoint
into a layer (RFC §10).

The engine runs none of its code. What it holds is a manifest — what the
endpoint serves: Enrichers, recall channels, FeatureProviders and
Rerankers — and every hook call becomes one JSON request to it, under
the same budget and breaker a local layer's runs under. A slow or failing
endpoint costs the layer its call, never the request.

    GET  {base}/manifest   the manifest; checked against the engine's copy at setup
    GET  {base}/token      {"token": "..."} — what enters the cache key
    POST {base}/enrich     {"enricher": name, "keys": [[tmdb_id, media_type], ...]}
                           → one payload or null per key, in their order
    POST {base}/recall     {"channel": name, "seeds": [[tmdb_id, media_type], ...]}
                           → per seed, a list of [tmdb_id, media_type, score?]
    POST {base}/features   {"provider": index, "seeds": [entity], "cands": [entity],
                            "overview_sim": [[...]], "core_vectors": [[...]] | null}
                           → [seed][candidate][spec], numbers
    POST {base}/rerank     {"reranker": name, "rows": [row, ...]} → the rows, reranked

    entity = {"key": [tmdb_id, media_type], "ext": {...}, "via": "...",
              "info": {... the fields of the core's row the provider asks for}}

Nothing else crosses the wire: no SQL, no user, no request context —
and `describe`, a synchronous hook, is not offered. Tables, migrations,
jobs and embedding spaces are the endpoint's own business. What a
provider may read of a title is declared in the manifest (`info`), and a
value that is not JSON never leaves the process.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import math
import threading
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from loguru import logger

from .api import API_VERSION, FeatureSpec, LAYER_NAME, LayerError, Recalled
from .runtime import LayerValueError

__all__ = ["RemoteError", "RemoteLayer", "parse_manifest"]


class RemoteError(RuntimeError):
    """The endpoint did not answer as it should — unreachable, too slow,
    or with a status that is not success. The hook failed; it is counted
    like any failure and the answer goes on without it."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# What crosses the wire
# ---------------------------------------------------------------------------

_DROP = object()


def _jsonable(value: Any) -> Any:
    """What may go over the wire: JSON's own values, and containers of
    them. Anything else — a datetime, a vector's buffer, a set — is left
    out, key by key, rather than failing the call over a field nobody
    asked for."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return _DROP if isinstance(value, float) and not math.isfinite(value) else value
    if isinstance(value, Mapping):
        return {str(key): item for key, item in ((k, _jsonable(v)) for k, v in value.items())
                if item is not _DROP}
    if isinstance(value, (list, tuple)):
        return [item for item in (_jsonable(v) for v in value) if item is not _DROP]
    return _DROP


def _entity(entity: Any, fields: Sequence[str] = ()) -> Dict[str, Any]:
    """One side of a pair as it is sent: its key, what the Enrichers wrote,
    the channel that recalled it, and the fields of the core's row asked for."""
    info = entity.info if isinstance(entity.info, Mapping) else {}
    sent: Dict[str, Any] = {}
    for field in fields:
        value = _jsonable(info.get(field))
        if value is not _DROP:
            sent[field] = value
    return {
        "key": [entity.key[0], entity.key[1]],
        "ext": {str(layer): dict(data) for layer, data in (entity.ext or {}).items()},
        "via": entity.via,
        "info": sent,
    }


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------

_MANIFEST_KEYS = ("name", "version", "api_version", "features", "enrichers", "channels",
                  "rerankers")
_SPEC_KEYS = ("name", "label", "default_weight", "boring", "lo", "hi")
_FEATURE_KEYS = ("specs", "requires", "info", "needs_core_vector")
_ENRICHER_KEYS = ("name", "scope", "provides")
_CHANNEL_KEYS = ("name", "order", "gate_exempt", "max_per_seed")
_RERANKER_KEYS = ("name", "stage", "order", "replaces")


def _object(value: Any, where: str, allowed: Sequence[str]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise LayerError(f"remote layer manifest: {where} must be an object, not "
                         + type(value).__name__)
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise LayerError(f"remote layer manifest: unknown keys in {where}: "
                         f"{', '.join(unknown)}")
    return dict(value)


def _objects(value: Any, where: str, allowed: Sequence[str]) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise LayerError(f"remote layer manifest: {where} must be a list")
    return [_object(item, f"{where}[{i}]", allowed) for i, item in enumerate(value)]


def _texts(value: Any, where: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) \
            or not all(isinstance(item, str) and item for item in value):
        raise LayerError(f"remote layer manifest: {where} must be a list of names")
    return tuple(value)


def parse_manifest(manifest: Any) -> Dict[str, Any]:
    """A remote layer's manifest as the engine keeps it: checked for shape
    and in JSON's own types, so the endpoint's copy can be compared to it.
    A `LayerError` names what is wrong.

    `manifest` is the parsed object, or the path of a JSON file holding
    it. What each component must satisfy beyond its shape — a channel's
    order, a feature's name — is asked by the registry like any layer's."""
    if isinstance(manifest, (str, Path)):
        try:
            manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise LayerError(f"remote layer manifest {str(manifest)!r} cannot be read: {e}"
                             ) from None
    doc = _object(manifest, "the manifest", _MANIFEST_KEYS)
    name, version = doc.get("name"), doc.get("version")
    if not isinstance(name, str) or not LAYER_NAME.fullmatch(name):
        raise LayerError(f"remote layer manifest: name {name!r} must be lower-case letters"
                         " and underscores")
    if not isinstance(version, str) or not version.strip():
        raise LayerError("remote layer manifest: version must be a non-empty string")
    api = doc.get("api_version", API_VERSION)
    if isinstance(api, bool) or not isinstance(api, int):
        raise LayerError(f"remote layer manifest: api_version {api!r} must be an integer")

    features: List[Dict[str, Any]] = []
    for i, item in enumerate(_objects(doc.get("features"), "features", _FEATURE_KEYS)):
        where = f"features[{i}]"
        if not item.get("specs"):
            raise LayerError(f"remote layer manifest: {where}.specs must hold at least one"
                             " feature")
        specs = []
        for j, raw in enumerate(_objects(item.get("specs"), f"{where}.specs", _SPEC_KEYS)):
            specs.append(FeatureSpec(
                str(raw.get("name") or ""), str(raw.get("label") or ""),
                raw.get("default_weight", 0.0),
                boring=bool(raw.get("boring", False)), lo=raw.get("lo", -1.0),
                hi=raw.get("hi", 1.0)))
        features.append({
            "specs": [{key: getattr(spec, key) for key in _SPEC_KEYS} for spec in specs],
            "requires": _texts(item.get("requires"), f"{where}.requires"),
            "info": _texts(item.get("info"), f"{where}.info"),
            "needs_core_vector": bool(item.get("needs_core_vector", False)),
        })
    enrichers = [{
        "name": item.get("name"), "scope": item.get("scope", "both"),
        "provides": _texts(item.get("provides"), f"enrichers[{i}].provides"),
    } for i, item in enumerate(_objects(doc.get("enrichers"), "enrichers", _ENRICHER_KEYS))]
    channels = [{
        "name": item.get("name"),
        "order": item.get("order", 100),  # after the core's four channels
        "gate_exempt": bool(item.get("gate_exempt", False)),
        "max_per_seed": item.get("max_per_seed", 60),
    } for i, item in enumerate(_objects(doc.get("channels"), "channels", _CHANNEL_KEYS))]
    rerankers = [{
        "name": item.get("name"), "stage": item.get("stage", "pre_cache"),
        "order": item.get("order", 0), "replaces": item.get("replaces"),
    } for i, item in enumerate(_objects(doc.get("rerankers"), "rerankers", _RERANKER_KEYS))]
    return {"name": name, "version": version, "api_version": api, "features": features,
            "enrichers": enrichers, "channels": channels, "rerankers": rerankers}


# ---------------------------------------------------------------------------
# The transport
# ---------------------------------------------------------------------------

#: A test double for the wire: `transport(method, path, body) -> (status, answer)`.
_Transport = Callable[[str, str, Any], Any]


def _auth(token: Optional[str], headers: Optional[Mapping[str, str]]) -> Dict[str, str]:
    return {**(headers or {}), **({"Authorization": f"Bearer {token}"} if token else {})}


class _Link:
    """One endpoint's transport.

    A loop of its own, in a daemon thread, holds one pooled session. The
    engine calls hooks from its own loop (Enrichers, channels) and from
    worker threads (providers and rerankers with `offload`); both reach
    the same session through here, and a call the engine gives up on is
    taken off the wire too, not left running to its own timeout.
    """

    def __init__(self, base: str, headers: Mapping[str, str], timeout_s: float,
                 transport: Optional[_Transport] = None) -> None:
        self.base = base.rstrip("/")
        self._headers = dict(headers)
        self._timeout_s = timeout_s
        self._transport = transport  # a test double: no socket, no thread hop skipped
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._session: Any = None

    def start(self) -> None:
        """Open the link: the thread and its loop. Once; later calls do nothing."""
        with self._lock:
            if self._thread is not None:
                return
            ready = threading.Event()
            thread = threading.Thread(target=self._serve, args=(ready,),
                                      name=f"cine-rec-layer {self.base}", daemon=True)
            thread.start()
            if not ready.wait(timeout=10.0):
                raise RuntimeError(f"the link to {self.base} did not start")
            self._thread = thread
            atexit.register(self.close)

    def _serve(self, ready: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    async def _request(self, method: str, path: str, body: Any) -> Any:
        if self._transport is not None:
            status, answer = await self._transport(method, path, body)
        else:
            import aiohttp

            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=self._timeout_s))
            try:
                async with self._session.request(
                        method, f"{self.base}/{path.lstrip('/')}", headers=self._headers,
                        json=body) as response:
                    status = response.status
                    raw = await response.read()
            except asyncio.TimeoutError:
                raise RemoteError(f"{method} {path}: no answer in time") from None
            except aiohttp.ClientError as e:
                # The type only: aiohttp's messages carry the whole URL.
                raise RemoteError(f"{method} {path}: {type(e).__name__}") from None
            if status != 200:
                raise RemoteError(f"{method} {path}: HTTP {status}", status)
            try:
                answer = json.loads(raw)
            except ValueError:
                raise LayerValueError(f"{method} {path}: the answer is not JSON") from None
        if status != 200:
            raise RemoteError(f"{method} {path}: HTTP {status}", status)
        return answer

    def _submit(self, method: str, path: str, body: Any) -> Tuple[Future, Callable[[], None]]:
        """The request on the link's loop, and how to take it off again."""
        self.start()
        loop = self._loop
        assert loop is not None
        guard: Dict[str, Any] = {}

        async def run() -> Any:
            guard["task"] = asyncio.current_task()
            if guard.get("abandoned"):
                raise asyncio.CancelledError
            return await self._request(method, path, body)

        future = asyncio.run_coroutine_threadsafe(run(), loop)

        def abandon() -> None:
            guard["abandoned"] = True
            task = guard.get("task")
            if task is not None and not task.done():
                loop.call_soon_threadsafe(task.cancel)

        return future, abandon

    async def call(self, method: str, path: str, body: Any = None) -> Any:
        """One request, awaited. Cancelled by the engine's budget, the
        request is cancelled with it."""
        future, abandon = self._submit(method, path, body)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            abandon()
            raise

    def call_sync(self, method: str, path: str, body: Any = None) -> Any:
        """One request from a worker thread, waited for. The engine's
        budget is what gives up on it; the link's own timeout is what
        ends it on the wire."""
        future, _abandon = self._submit(method, path, body)
        return future.result()

    def close(self) -> None:
        """Shut the link: its session, then its loop. Never raises — it
        runs at exit too."""
        thread, self._thread = self._thread, None
        loop, self._loop = self._loop, None
        if thread is None or loop is None:
            return

        async def shut() -> None:
            if self._session is not None:
                await self._session.close()

        try:
            asyncio.run_coroutine_threadsafe(shut(), loop).result(timeout=5)
        except Exception:  # noqa: BLE001 — a link that is already gone is closed
            pass
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# The components, each one request
# ---------------------------------------------------------------------------

class _RemoteEnricher:
    def __init__(self, link: _Link, declared: Mapping[str, Any]) -> None:
        self._link = link
        self.name = declared["name"]
        self.scope = declared["scope"]
        self.provides = frozenset(declared["provides"])

    async def enrich(self, ctx: Any, keys: Sequence[Any]) -> Dict[Any, Any]:
        answer = await self._link.call("POST", "/enrich", {
            "enricher": self.name, "keys": [[key[0], key[1]] for key in keys]})
        if not isinstance(answer, Sequence) or isinstance(answer, (str, bytes)) \
                or len(answer) != len(keys):
            raise LayerValueError(f"/enrich must answer one payload or null per key"
                                  f" ({len(keys)}), got {type(answer).__name__}")
        return {tuple(key): payload for key, payload in zip(keys, answer) if payload is not None}


class _RemoteChannel:
    def __init__(self, link: _Link, declared: Mapping[str, Any]) -> None:
        self._link = link
        self.name = declared["name"]
        self.order = declared["order"]
        self.gate_exempt = declared["gate_exempt"]
        self.max_per_seed = declared["max_per_seed"]

    async def recall(self, ctx: Any, seeds: Sequence[Any]) -> Any:
        """One list of rows per seed, each `[tmdb_id, media_type, score?]`
        on the wire, as the `Recalled` the engine reads from any channel."""
        answer = await self._link.call("POST", "/recall", {
            "channel": self.name, "seeds": [[seed[0], seed[1]] for seed in seeds]})
        if not isinstance(answer, Sequence) or isinstance(answer, (str, bytes)):
            raise LayerValueError("/recall must answer one list of rows per seed, not "
                                  + type(answer).__name__)
        return [self._recalled(rows, si) for si, rows in enumerate(answer)]

    @staticmethod
    def _recalled(rows: Any, si: int) -> List[Recalled]:
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise LayerValueError(f"/recall: seed {si} got {type(rows).__name__}, not a list"
                                  " of rows")
        out: List[Recalled] = []
        for row in rows:
            try:
                key = (int(row[0]), str(row[1]))
                score = None if len(row) == 2 else float(row[2])
            except (TypeError, IndexError, ValueError):
                raise LayerValueError(
                    f"/recall: seed {si} got the row {row!r}, which is not"
                    " [tmdb_id, media_type, score?]") from None
            out.append(Recalled(key, score))
        return out


class _RemoteFeature:
    offload = True  # a request cannot be awaited from the engine's own loop

    def __init__(self, link: _Link, index: int, declared: Mapping[str, Any]) -> None:
        self._link = link
        self._index = index
        self.specs = tuple(FeatureSpec(**spec) for spec in declared["specs"])
        self.requires = frozenset(declared["requires"])
        self.needs_core_vector = declared["needs_core_vector"]
        self._fields = declared["info"]

    def compute_batch(self, seeds: Sequence[Any], cands: Sequence[Any],
                      pair: Any = None) -> Any:
        core = None if pair is None or pair.core_vectors is None else [
            [list(cell) for cell in row] for row in pair.core_vectors]
        return self._link.call_sync("POST", "/features", {
            "provider": self._index,
            "seeds": [_entity(seed, self._fields) for seed in seeds],
            "cands": [_entity(cand, self._fields) for cand in cands],
            "overview_sim": [] if pair is None else [list(row) for row in pair.overview_sim],
            "core_vectors": core,
        })


class _RemoteReranker:
    offload = True

    def __init__(self, link: _Link, declared: Mapping[str, Any]) -> None:
        self._link = link
        self.name = declared["name"]
        self.stage = declared["stage"]
        self.order = declared["order"]
        self.replaces = declared["replaces"]

    def rerank(self, ctx: Any, rows: List[dict]) -> List[dict]:
        """The endpoint's rows, each over the row it was — so what could
        not cross the wire is still there when it comes back."""
        answer = self._link.call_sync("POST", "/rerank", {
            "reranker": self.name, "rows": [_jsonable(row) for row in rows]})
        if not isinstance(answer, list):
            raise LayerValueError("/rerank must answer a list of rows, not "
                                  + type(answer).__name__)

        def key(row: Mapping) -> tuple:
            return (row.get("tmdb_id"), row.get("media_type") or "movie")

        # A row is its (tmdb_id, media_type): a movie and a series may share
        # an id. An answer row that dropped its media_type still finds its
        # original by the id, when only one row had that id.
        originals = {key(row): row for row in rows}
        id_counts = Counter(row.get("tmdb_id") for row in rows)
        by_id = {row.get("tmdb_id"): row for row in rows
                 if id_counts[row.get("tmdb_id")] == 1}

        def original(row: Mapping) -> Mapping:
            if row.get("media_type"):
                return originals.get(key(row), {})
            return by_id.get(row.get("tmdb_id"), {})

        return [{**original(row), **row} if isinstance(row, Mapping)
                else row  # not a row: the engine says so
                for row in answer]


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

class RemoteLayer:
    """An HTTP endpoint as a layer: no code of it runs here.

    `RemoteLayer(url, manifest)` — the manifest is the parsed object, or
    the path of the JSON file holding it; `RemoteLayer.discover(url)`
    asks the endpoint for it. The layer's name and version are the
    manifest's.

    `setup` opens the link and asks the endpoint for its manifest: one
    that serves a different layer — another version, another feature in
    another order — is a layer that failed to load, since its answers
    would be read wrong. An endpoint that cannot be reached at all is
    not: it is logged, the layer loads, and its hooks fail and recover
    on their own, behind the breaker. `verify=False` never asks.

    `token` is sent as a bearer token, `headers` as they are; neither is
    logged. `timeout_ms` bounds one request on the wire — the budget a
    hook runs under is the registry's, in the config file. A remote layer
    is never shown a user: the context of a hook does not cross the wire,
    so `reads_user_data` stays False.
    """

    reads_user_data = False

    def __init__(self, url: str, manifest: Any = None, *, token: Optional[str] = None,
                 headers: Optional[Mapping[str, str]] = None, timeout_ms: float = 5000.0,
                 verify: bool = True, transport: Optional[_Transport] = None) -> None:
        if manifest is None:
            raise LayerError("a remote layer needs the endpoint's manifest: pass it, or"
                             " use RemoteLayer.discover(url)")
        self.manifest = parse_manifest(manifest)
        self.name = self.manifest["name"]
        self.version = self.manifest["version"]
        self.api_version = self.manifest["api_version"]
        self.verify = verify
        self._link = _Link(url, _auth(token, headers), timeout_ms / 1000.0, transport)
        self._features = tuple(_RemoteFeature(self._link, i, declared)
                               for i, declared in enumerate(self.manifest["features"]))
        self._enrichers = tuple(_RemoteEnricher(self._link, declared)
                                for declared in self.manifest["enrichers"])
        self._channels = tuple(_RemoteChannel(self._link, declared)
                               for declared in self.manifest["channels"])
        self._rerankers = tuple(_RemoteReranker(self._link, declared)
                                for declared in self.manifest["rerankers"])

    @classmethod
    async def discover(cls, url: str, **options: Any) -> "RemoteLayer":
        """The layer an endpoint says it is: its manifest, fetched, then
        the layer built from it."""
        link = _Link(url, _auth(options.get("token"), options.get("headers")), 5.0,
                     options.get("transport"))
        try:
            manifest = await link.call("GET", "/manifest")
        finally:
            link.close()
        return cls(url, manifest, **options)

    def features(self) -> Tuple[Any, ...]:
        return self._features

    def enrichers(self) -> Tuple[Any, ...]:
        return self._enrichers

    def channels(self) -> Tuple[Any, ...]:
        return self._channels

    def rerankers(self) -> Tuple[Any, ...]:
        return self._rerankers

    async def setup(self, pool: Any, config: Mapping[str, Any]) -> None:
        self._link.start()
        if not self.verify:
            return
        try:
            served = parse_manifest(await self._link.call("GET", "/manifest"))
        except RemoteError as e:
            logger.warning(f"layers: {self.name}: the endpoint could not be asked for its"
                           f" manifest ({e}); its hooks will tell")
            return
        for key in ("name", "version", "api_version", "features", "enrichers", "channels",
                    "rerankers"):
            if served[key] != self.manifest[key]:
                raise RuntimeError(
                    f"{self._link.base} serves a different layer in {key}: the engine was"
                    f" built from {self.name} {self.version}'s manifest")

    async def cache_token(self, pool: Any) -> str:
        try:
            answer = await self._link.call("GET", "/token")
        except RemoteError as e:
            if e.status == 404:
                return ""  # the endpoint has no token to give
            raise
        if isinstance(answer, Mapping):
            answer = answer.get("token")
        return "" if answer is None else str(answer)

    def close(self) -> None:
        self._link.close()
