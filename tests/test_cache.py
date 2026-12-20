"""Cache shim tests — the in-process fallback used when Redis is absent."""

import asyncio

from cine_rec_engine.cache import _TTLCache


async def test_set_get_roundtrip():
    c = _TTLCache()
    await c.set("k", [1, 2], ttl=60)
    assert await c.get("k") == [1, 2]


async def test_ttl_expiry():
    c = _TTLCache()
    await c.set("k", "v", ttl=0)
    await asyncio.sleep(0.01)
    assert await c.get("k") is None


async def test_set_nx_semantics():
    c = _TTLCache()
    assert await c.set_nx("lock", "1", ttl=60) is True   # first taker wins
    assert await c.set_nx("lock", "1", ttl=60) is False  # second blocked
    await c.delete("lock")
    assert await c.set_nx("lock", "1", ttl=60) is True   # released


async def test_exists_and_delete():
    c = _TTLCache()
    await c.set("k", {"a": 1}, ttl=60)
    assert await c.exists("k") is True
    await c.delete("k")
    assert await c.exists("k") is False


async def test_missing_key_is_none():
    c = _TTLCache()
    assert await c.get("nope") is None


async def test_reweight_survives_the_cache_round_trip():
    """A cache hit hands the payload back JSON-restored — int keys become
    strings. The re-weight must give the same answer as on the live
    objects, or a `seed_weights` call returns an empty list after the
    first request."""
    from cine_rec_engine.find_similar import _reweight_from_raw

    payload = {
        "results": [{"tmdb_id": 27205, "score": 0.6, "media_type": "movie"},
                    {"tmdb_id": 680, "score": 0.4, "media_type": "movie"}],
        "seed_ids": [155, 278],
        "raw_per_seed": {27205: {155: 0.5, 278: 0.7}, 680: {155: 0.4, 278: 0.4}},
    }
    seed_weights = {155: 2.0, 278: 1.0}
    live = _reweight_from_raw(payload["seed_ids"], payload["raw_per_seed"],
                              payload["results"], seed_weights)

    c = _TTLCache()
    await c.set("rec:k", payload, ttl=60)
    restored = await c.get("rec:k")
    assert set(restored["raw_per_seed"]) == {"27205", "680"}  # what a hit looks like
    hit = _reweight_from_raw(restored["seed_ids"], restored["raw_per_seed"],
                             restored["results"], seed_weights)

    assert [r["tmdb_id"] for r in hit] == [27205, 680]
    assert [r["score"] for r in hit] == [r["score"] for r in live]


class _StubRedis:
    """The slice of redis.asyncio.Redis the adapter talks to: values are
    str/bytes only, the TTL is `ex`, set-if-absent is `nx=True`."""

    def __init__(self):
        self.data = {}
        self.ttl = {}

    async def ping(self):
        return True

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.data:
            return None
        self.data[key] = value
        self.ttl[key] = ex
        return True

    async def exists(self, key):
        return int(key in self.data)

    async def delete(self, key):
        self.data.pop(key, None)


def _use_redis(monkeypatch, stub):
    from cine_rec_engine import cache as cache_mod

    monkeypatch.setattr(cache_mod, "_client", stub)
    monkeypatch.setattr(cache_mod, "_client_checked", True)
    monkeypatch.setattr(cache_mod, "_redis_cache", cache_mod._RedisJsonCache(stub))
    monkeypatch.setattr(cache_mod, "_fallback", None)
    return cache_mod


async def test_redis_mode_speaks_the_engine_surface(monkeypatch):
    """A raw redis client cannot: it has no set_nx, rejects a `ttl`
    kwarg and dict values, so every engine write failed inside the
    callers' try/except and Redis mode cached nothing."""
    cache_mod = _use_redis(monkeypatch, _StubRedis())
    stub = cache_mod._client

    c = await cache_mod.get_cache()
    assert c is not stub and c.is_connected()

    await c.set("rec:k", {"results": [1], "raw": {155: 0.5}}, ttl=60)
    assert stub.ttl["rec:k"] == 60  # the TTL travels as ex
    # same round trip as the in-process fallback: int keys come back str
    assert await c.get("rec:k") == {"results": [1], "raw": {"155": 0.5}}
    assert await c.set_nx("lock", "1", ttl=15) is True
    assert await c.set_nx("lock", "1", ttl=15) is False
    assert await c.exists("lock") is True
    await c.delete("lock")
    assert await c.exists("lock") is False
    assert await c.get("nope") is None


async def test_dead_redis_falls_back_to_the_local_cache(monkeypatch):
    class _Down(_StubRedis):
        async def ping(self):
            raise ConnectionError("redis down")

    cache_mod = _use_redis(monkeypatch, _Down())
    c = await cache_mod.get_cache()
    assert isinstance(c, cache_mod._TTLCache)
    await c.set("k", "v", ttl=60)
    assert await c.get("k") == "v"
