---
name: cine-rec-engine-guide
description: Use this skill to understand or change the recommendation engine — find_similar flow, scoring, weights, user personalization, layers, and the invariants that must not break
---

# cine-rec-engine — Engine Guide

## The one request → what happens

```python
rec = RecommendationService(); await rec.initialize(pool)
results = await rec.find_similar(155, limit=30)          # similar titles
results = await rec.recommend_for_user(user_id)           # personalized
```

`find_similar` is ten stages, one module each under
`cine_rec_engine/similar/`; `pipeline.py` runs them in order and times
each into `/metrics`. `find_similar.py` keeps its exported names —
tests and benchmarks patch through it (`similar/seam.py`).

1. `resolve` — the arguments into a `SimilarRequest` (seeds as int |
   [int] | [(id, media_type)], ≤1000) and the cache key.
2. `cache_io` — the lookup; on a hit only stages 1, 2 and 9 run.
3. `seeds` — seed info (`get_movie_info_batch`, optional cinematic tags
   — degrade off if the table is missing), on-demand TMDB sync for cold
   seeds (`tmdb_recs.py`; skipped with no `TMDB_API_KEY`, 4xx is
   non-retryable by design), then the layers' Enrichers.
4. `recall` — all channels in parallel (`queries.py`): genre +
   popularity, keywords, cast, director (auteur), TMDB behavioral graph,
   KNN (needs pgvector + an embedding column), fine-tuned KNN; the
   layers' channels beside them. Missing infrastructure latches the
   channel off for the process.
5. `prefilter` (`enrich.py`) — session filters, the rating and vote
   floors, the genre gate, the curated cap; a reserved seat for the
   layers' rows.
6. `enrich_pool` (`enrich.py`) — batch enrichment for candidates (one
   query per few fields), the semantic similarity of every pair; the
   layers' Enrichers last, over the final pool.
7. `score` (`score.py`) — the layers' FeatureProviders, then the hot
   path: per-entity profile built ONCE (canonical genres, keyword/cast/
   company sets, bigrams, scalars), `_score_pair_fast` per (candidate,
   seed): single accumulation pass, no intermediate list, plus the
   layers' one number per pair.
8. `rerank` (`rerank.py`) — same-story dedup, the two auteur decays, MMR
   diversification (incremental max-sim); the layers' `pre_cache`
   Rerankers among them. The cache store follows this stage.
9. `personalize` — watched/rated/disliked exclusion + **saga
   advancement** (watched Rocky I → recommend II), then media-type
   balancing (movie/tv ratio follows seeds, 10% minority floor), noise if
   requested; the layers' `post_cache` Rerankers, then the limit.

`recommend_for_user` (service.py): top-w_i seeds (+watchlist for
intent-only users) + user-vector ANN channel
(`generate_user_vector_candidates`) → the same `find_similar` path with
`user_id=` for hard filters.

## Weights: three sources

- `config.HEURISTIC_WEIGHTS` — hand-set coefficients over 28 named
  features (`FEATURE_NAMES`); the always-on baseline.
- `cine_rec_engine/weights.json` — 22 fitted coefficients; opt in with
  `CINE_REC_SCORER=learned`. Partial application: learned values override
  the heuristic per feature; missing features keep heuristic values.
- `ACTIVE_WEIGHTS = LEARNED or HEURISTIC` is the request default; a solo
  embedding model (`rec_model=`) overrides the cosine weight.
- A layer's features — outside the 28: `score = core + Σ weight × value`.
  Their weights start at 0 and come from the layers config file, or from
  a weights file's dotted names (`<layer>.<feature>`); with no layer
  enabled nothing is computed.

## Layers

A layer loads only when it is asked for by name (`CINE_REC_LAYERS`, a
file in `CINE_REC_LAYER_PATHS`, or given in code) and its hooks join
stages 3, 4, 6, 7, 8 and 9, each under a budget and a circuit breaker
(`cine_rec_engine/layers/runtime.py`). The registry is built in
`initialize`, never at import. `docs/layers.md` is how to use and write
one; `docs/rfc-layers.md` is the design (§15: what was settled against
the first real layer).

## Invariants (breaking these breaks the product)

1. **Golden parity**: `tests/golden_feature_vectors.json` pins
   `feature_vector` exactly and `_score_pair_fast` to ≤1 ULP. Changing
   the feature space ⇒ regenerate golden IN THE SAME COMMIT.
2. Feature order == `FEATURE_NAMES` == `HEURISTIC_WEIGHTS` key order ==
   `w_list` positions. `_score_pair_fast` indexes weights positionally.
3. Float sums over sets iterate **sorted** (hash-seed determinism).
4. Every optional channel degrades to empty — never raises. Every layer
   hook too: a failing layer switches itself off and marks the answer
   degraded; it never fails a request.
5. (id, media_type) everywhere; bare ids collide across movie/tv.
6. Performance numbers in README are measured — re-measure before
   changing them (`benchmarks/bench_scoring.py`, `bench_e2e.py`).
7. With no layer enabled every output is identical: the snapshot cases
   in `tests/test_find_similar_snapshot.py` pin the stages. Never
   regenerate them for layers work.
8. A layer never touches the core's feature space — no feature joins the
   28 for a layer's sake — and its storage is a fourth write-disjoint
   layer: written only by its own migrations and jobs.

## Where to touch what

- A feature that is not staying in the core → a layer's
  `FeatureProvider` (`cine_rec_engine/layers/`; start from
  `examples/layers/same_language/` or `cine-rec layers new`). Nothing in
  the core moves and no golden file changes.
- A feature joining the core → `FEATURE_NAMES` + `HEURISTIC_WEIGHTS` +
  both vector paths (`_vec_from_profiles` AND `_score_pair_fast`) +
  golden regen. Weights start at 0.0 in the heuristic; values come from
  fitting, not guesswork (see the privacy policy in AGENTS.md before
  documenting tuning).
- A recall channel → a layer's `RecallChannel` when it is not staying in
  the core; in the core, `queries.py` (return rows with `via` tag +
  `knn_similarity` if semantic) + `similar/recall.py`.
- A rerank step → `similar/rerank.py` (stage 8) or `similar/personalize.py`
  (stage 9), or a layer's `Reranker` (`replaces=` stands in for a core
  step, `pre_cache` only).
- The layer API itself → `cine_rec_engine/layers/`: `api.py` (the
  Protocols), `registry.py`, `runtime.py`, `hooks.py`. A change a layer
  would have to follow raises `API_VERSION` (provisional —
  `docs/stability.md`).
- Per-user logic → `user_weights.py` (pure, spec §D — every branch is
  tested) or `watched.py` (exclusions), never inside the scoring loop.
