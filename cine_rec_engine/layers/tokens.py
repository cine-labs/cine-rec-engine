"""What the enabled layers add to the cache key (RFC §9).

Every enabled layer enters the key, so a result computed with one is
never served to a deployment without it — or with another version of it,
or after its data was rebuilt, or after its weights or settings changed.

The key gains one part, `:ly=<digest>`: twelve characters of a SHA-1
over each layer's name, version, data token and settings, and the
extension weights. The data token is what the layer's `cache_token()`
returns — "the build id", typically — and it is read at most once a
minute per layer and kept in memory: a finished build job empties the
cache of its stale results within a minute, with no query per request.
A read has its own short budget and never fails a request: one that
raises or is too slow leaves the token as it was.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from dataclasses import asdict
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from loguru import logger

__all__ = [
    "KEY_CHARS",
    "READ_TIMEOUT_S",
    "REFRESH_S",
    "TokenKey",
]

#: How long a layer's data token is trusted before it is read again.
REFRESH_S = 60.0
#: The length of the digest that enters the key.
KEY_CHARS = 12
#: How long one token read may take: it runs on the request path (once a
#: minute), so a slow query must not hold the requests behind it.
READ_TIMEOUT_S = 2.0

Token = Tuple[str, float]  # what `cache_token()` said, and when


def _settings_digest(settings: Any) -> str:
    try:
        text = json.dumps(asdict(settings), sort_keys=True, default=str)
    except TypeError:
        text = repr(settings)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


class TokenKey:
    """The `ly` part of the cache key for one registry. One object per
    registry: the tokens it read are what keep the query away."""

    __slots__ = ("_layers", "_tokens", "_last", "_clock")

    def __init__(self, layers: Sequence[Any], clock: Optional[Callable[[], float]] = None):
        self._layers = tuple(layers)
        self._tokens: Dict[str, Token] = {}
        self._last: Optional[Tuple[Tuple[Any, ...], str]] = None
        self._clock = clock or time.monotonic

    async def value(self, pool: Any, weights: Sequence[float] = ()) -> str:
        """The digest, for these layers and these extension weights. Reads a
        layer's token when the one it has is a minute old; a token that
        cannot be read stays what it was."""
        now = self._clock()
        for bound in self._layers:
            token, read_at = self._tokens.get(bound.name, ("", float("-inf")))
            if now - read_at >= REFRESH_S:
                self._tokens[bound.name] = (await self._read(bound, pool, token), now)
        tokens = tuple(self._tokens[bound.name][0] for bound in self._layers)
        frozen = tuple(weights)
        if self._last is not None and self._last[0] == (tokens, frozen):
            return self._last[1]
        text = ";".join(
            f"{bound.name}={bound.version}:{token}:{_settings_digest(bound.settings)}"
            for bound, token in zip(self._layers, tokens))
        text += f";weights={frozen!r}"
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:KEY_CHARS]
        self._last = ((tokens, frozen), key)
        return key

    async def _read(self, bound: Any, pool: Any, previous: str) -> str:
        hook = getattr(bound.layer, "cache_token", None)
        if hook is None:
            return previous
        try:
            token = hook(pool)
            if inspect.isawaitable(token):
                token = await asyncio.wait_for(token, READ_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — freshness is all a token is; never a failure
            logger.warning(f"layers: {bound.name}: cache token could not be read "
                           f"({e!r}); keeping the last one")
            return previous
        return "" if token is None else str(token)
