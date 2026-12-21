# Architecture

One request through the engine, end to end — ten stages, each one a
module under `cine_rec_engine/similar/`:

```mermaid
flowchart LR
    seeds["Seeds<br/>(ids or id:media_type)"] --> resolve["1 Resolve<br/>2 Cache lookup"]
    resolve --> info["3 Seed info<br/>+ layers' Enrichers"]
    info --> recall
    subgraph recall["4 Recall (SQL, concurrent)"]
        genre["Genre SQL"]
        knn["KNN pgvector*"]
        tmdbg["TMDB behavior graph*"]
        director["Director / writer"]
        gem["Hidden gems / trending"]
        layers["Layer channels"]
    end
    recall --> prefilter["5 Prefilter<br/>floors · genre gate · layer intake"]
    prefilter --> enrich["6 Enrichment:<br/>people, keywords, companies<br/>+ layers' Enrichers"]
    enrich --> scoring["7 Score: 28-feature vector × weights<br/>+ Σ layer weight × value"]
    scoring --> rerank["8 Rerank: dedup · auteur decays · MMR<br/>+ layers' Rerankers"]
    rerank --> store["Cache store"]
    store --> tail["9 Per-user pass: watched/dislikes + tilt<br/>media balance · limit"]
    tail --> out["Ranked results + WHY"]
    style layers fill:#f0fff4
    style out fill:#f0fff4
```

`*` optional channels — when pgvector embeddings or the TMDB graph are
absent the channel switches off instead of failing (**degrade, never
fail**: every optional input behaves this way, Redis, cinematic tags and
every layer hook included).

| Stage | Module | What |
|---|---|---|
| 1 | `resolve.py` | the arguments into a `SimilarRequest`, and the cache key |
| 2 | `cache_io.py` | the lookup; re-weighting a cached list by `seed_weights` |
| 3 | `seeds.py` | the seeds' info, the optional cinematic tags, the layers' Enrichers |
| 4 | `recall.py` | the four core channels in parallel, the layers' channels beside them |
| 5 | `enrich.py` | session filters, the rating and vote floors, the genre gate, the curated cap — and a reserved seat for the layers' rows |
| 6 | `enrich.py` | crew, cast, keywords and the semantic similarity of every pair; the layers' Enrichers last, over the final pool |
| 7 | `score.py` | the layers' FeatureProviders, then the core loop: the vector times the weights, plus the layers' sum |
| 8 | `rerank.py` | the same-story dedup, the auteur decays, MMR — the layers' Rerankers among them |
| — | `cache_io.py` | the store, before the per-user pass |
| 9 | `personalize.py` | watched/rated exclusion, saga filters, media balance, exploration, the tilt — the layers' Rerankers after the cache, then the limit |
| — | `pipeline.py` | runs them in this order and times each into `/metrics` |

`cine_rec_engine.find_similar` keeps every name it exported, and tests
and benchmarks patch through it (`similar/seam.py`). With no layer
enabled the stages run exactly as they did before the split.

## The four write-disjoint layers

| Layer | Written by | Read by |
|---|---|---|
| **Catalog** (`tmdb_*`) | `ingest/` only | engine reads |
| **Raw user events** | your app only (`record_event`, `/v1/feedback`) | engine reads |
| **Derived user state** (stats, weights, vectors) | `user_stats`/`user_vector` recomputes only | engine reads |
| **A layer's storage** (`ext_<layer>` by default) | the layer's own migrations and jobs only | engine reads, read-only |

Catalog tables never store user data; user tables only receive raw
events; everything derived can be rebuilt from the raw events at any
time. A layer reads the catalog and the user tables and never writes to
them: its migrations create its tables and its jobs fill them — the only
place a layer writes — and on the request path every statement it runs
is read-only. TMDB ids are `(id, media_type)` pairs everywhere — movie
155 ≠ tv 155.

## Layers

A [layer](layers.md) adds to a score, to recall, to enrichment or to
the order of a list without the core changing: its hooks join stages 3,
4, 6, 7, 8 and 9, each under a budget and a circuit breaker, and the
core loop receives one extra number per pair. Layers run in Python. The
compiled scoring extension keeps computing the core and is unaffected
by them; the Rust service port (`rust/service`, exercised in CI only)
runs with no layer enabled and would have to refuse one if it ever
became the runtime path.

## Caching

- `rec:*` — the shared, **user-agnostic** find_similar payload (filters
  hash into the key); the per-user pass runs after the cache. With
  layers enabled the key carries a digest of each one — its name,
  version, data token, settings and the weights of its features — so a
  layer's build, an upgrade or a changed weight empties the cache of its
  results by itself. A list computed while a layer failed or was skipped
  is kept a minute, not an hour.
- `watched:` / `rated:` — per-user exclusion sets, 15 min TTL. An
  empty set is a valid cached value.
- `page:row:*` — deterministic page rows (gems/trending/discover).
- Redis when `CINE_REC_REDIS_URL` is set; an in-process TTL cache
  otherwise. Every cache call degrades on failure.

## Where the numbers come from

The 28-feature vector and both scoring paths are pinned by golden
vectors (exact for `feature_vector`, ≤1 ULP for the fast path) and
property tests (random inputs). Weights ship in
`cine_rec_engine/weights.json`; `eval/tune_weights.py` fits your own
from your own judgments. A layer's features live outside that vector:
the score of a pair is the core score plus `Σ weight × value` over the
layers, so adding one touches neither the vector nor its golden files.
