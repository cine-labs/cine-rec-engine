# Cine Rec Engine

> Extracted from a production self-hosted system — the same scorer serves real users daily. [Where this came from →](ORIGIN.md)

[![CI](https://github.com/cine-labs/cine-rec-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/cine-labs/cine-rec-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

> **Recommendations from your own database. No black-box API, no rented taste.**

**PostgreSQL in · ranked titles out · zero external calls on the hot path.**

**🖥️ [Try it in your browser — no install](https://cine-labs.github.io/cine-rec-engine/demo/)** — every recommendation precomputed by the real engine, each row with its *why*, plus two user personas producing entirely different lists. Recommendations are picked from the bundled **830-title demo catalog**, not from all of TMDB — point the engine at your own mirror (ingest included) for the full catalog. 📚 **[Documentation site](https://cine-labs.github.io/cine-rec-engine/)** — architecture, HTTP API reference, data contract, the public benchmark, and the stability policy.

![demo](docs/demo.gif)

## Try it in 60 seconds — no API key

```bash
git clone https://github.com/cine-labs/cine-rec-engine && cd cine-rec-engine/demo
docker compose up          # Postgres + 830 real titles + recommendations
```

That runs the full stack against a bundled 830-title demo catalog
(TMDB top-rated + their recommendation graphs, en-US, attribution
below) and prints, for The Dark Knight and Breaking Bad:

```
Because you watched  The Dark Knight  (2008)
  The Dark Knight Rises (2012)   why: same saga · same director
  The Batman (2022)              why: same style tags · shared keywords
  Memento (2000)                 why: same director · year window
```

A content-based recommendation engine for movies & series: give it one title
(or a user's whole watch history) and it returns similar titles, ranked by a
28-feature scorer. Learned weights for 22 of the features ship with it
([opt in](#the-published-weights)).

```
   your data (TMDB mirror + user events)        what you get back
  ┌───────────────────────────────┐            ┌───────────────────────┐
  │ PostgreSQL                    │            │ ranked similar titles │
  │  · tmdb_media + satellites    │            │  · score + why        │
  │  · (optional) embeddings      │──engine──► │  · movies/series mix  │
  │  · (optional) TMDB rec cache  │            │  · per-user filtering │
  │  · your watch/rating events   │            │  · saga advancement   │
  └───────────────────────────────┘            └───────────────────────┘
```

## Quick start

```bash
pip install cine-rec-engine               # PyPI (or: pip install -e ".[pg,redis]")
psql -d yourdb -f docs/schema.sql         # the tables it expects
# no psql? same thing, idempotent, user layer included:
cine-rec init --dsn postgresql://user:pw@localhost/yourdb
```

Empty database, no catalog yet? Skip to [Feeding it data](#feeding-it-data)
— or run the [demo](#try-it-in-60-seconds-no-api-key) with its bundled
830-title catalog.

```python
import asyncpg
from cine_rec_engine import RecommendationService

pool = await asyncpg.create_pool("postgresql://user:pw@localhost/yourdb")
rec = RecommendationService()
await rec.initialize(pool)

# Similar to one title
results = await rec.find_similar(155)  # The Dark Knight → [Batman Begins, …]

# Or the titles a user loved (movies AND series, auto-balanced)
results = await rec.find_similar(
    tmdb_id=[155, 27205, 1396],   # Dark Knight, Inception, Breaking Bad
    limit=60,
    user_id=42,                   # filters watched titles, advances sagas
)
```

Each result carries its evidence — score, matched features, media type —
so your UI can explain *why* it recommended something.

## Run it as a service

```bash
pip install "cine-rec-engine[serve]"
DATABASE_URL=postgresql://user:pw@localhost/yourdb \
    uvicorn cine_rec_engine.serve:app --port 8000
# or equivalently: cine-rec serve --port 8000
```

Or as a container (published on version tags, or build locally):

```bash
docker pull ghcr.io/cine-labs/cine-rec-engine:latest
docker run -p 8000:8000 -e DATABASE_URL=postgresql://user:pw@host/db \
    ghcr.io/cine-labs/cine-rec-engine:latest
# or: docker build -t cine-rec-engine . && docker run ... cine-rec-engine
```

Booting against an empty database? One env var applies the schema
first (idempotent — same files `cine-rec init` uses):

```bash
docker run -p 8000:8000 \
    -e DATABASE_URL=postgresql://user:pw@host/db \
    -e CINE_REC_AUTO_INIT=1 ghcr.io/cine-labs/cine-rec-engine:latest
```

For a self-host with compose (pool sizing, persistent feedback secret,
optional table-name map — all commented in place):

```bash
cd deploy && DATABASE_URL=postgresql://user:pw@host/db docker compose up -d
```

```bash
curl 'localhost:8000/v1/similar?seed=155:movie,1396:tv&limit=10&user_id=42&year_min=1995&genres=80'
curl 'localhost:8000/v1/for-user/42?include_why=true&limit=12&explore=0.15'
curl 'localhost:8000/v1/gorse/recommend/42?limit=12'   # Gorse adapter: ["155:movie",…]
curl 'localhost:8000/v1/page?user_id=42&rows=top_picks,because:155,discover,hidden_gems'
curl 'localhost:8000/v1/by-text?q=like+Inception+but+darker'
curl -X POST localhost:8000/v1/feedback -d '{"token":"<impression>","outcome":"watch","tmdb_id":111}'
curl 'localhost:8000/health'    # DB readiness, each enabled layer's status, vector columns that are missing
curl 'localhost:8000/metrics'   # latency (whole request and per stage), cache hit rate, channel coverage, layer hooks (Prometheus text)
```

`/v1/*` are the only data paths — the bare pre-1.0 aliases (`/similar`,
…) were deprecated since 0.14.0 and removed in 1.0.0 as
[docs/stability.md](docs/stability.md) promised. The service ships without users
or sessions: it is meant for an internal network or behind your own
gateway, and `CINE_REC_API_KEYS` turns on static-key auth
(`X-API-Key` or `Authorization: Bearer`) for every data route while
`/health` stays open for healthchecks.

`"degraded": true` in an answer means a part that should have shaped it
failed on the way — a recall channel, the embedding cosine, a layer. The
list is what the rest found, it is cached for a minute instead of an
hour, and the log says what failed. In Python, `find_similar_detailed`
returns `(results, degraded)`; `find_similar` returns the list alone.

A request with session filters (years, genres, runtime) that cannot be
read from the database is answered 503, not with an unfiltered list.

`/similar` is item-to-item — `user_id` optionally filters watched
titles, advances sagas, and gently tilts near-ties toward the user
(boost-only; the seed stays primary). Session filters (`year_min/max`,
`genres`, `exclude_genres`, `max_runtime`) apply at the recall level and
hash into the cache key. `/for-user` is the personalized row;
`explore=` reserves a deterministic discovery slice (novel AND relevant
— never noise). `/page` composes themed rows in one call — concurrent
execution, first-row-wins dedup, a stateless impression token per row,
and a `discover` row of adjacent-cluster titles. `/by-text` is the
no-history cold start (bring your own encoder via
`CINE_REC_ENCODER="module:function"`; falls back honestly otherwise).
`/feedback` closes the loop: verified impression token + outcome
(click/watch/skip/dislike) adjusts the user's weights transactionally —
no trainer, no cron. User vectors rebuild on demand behind every
endpoint. `model=minilm` runs a whole request in one embedding space.

## Integrating with Gorse

Use cine-rec as a Gorse [External
Recommender](https://gorse.io/docs/concepts/recommenders/external):
`GET /v1/gorse/recommend/{user_id}` returns
`["155:movie","1396:tv",…]`. Item IDs are `{tmdb_id}:{media_type}`;
Gorse user IDs must be numeric strings. Wire the script in
`gorse-config.toml` and put `external/cine_rec` in
`ranker.recommenders` (there is no `?recommender=` query param).

```bash
cd examples/gorse && docker compose up -d --build
docker compose run --rm bootstrap && docker compose run --rm sync
curl 'localhost:8087/api/recommend/42?n=5'
```

Details: [docs/gorse.md](docs/gorse.md) · example stack: [examples/gorse/](examples/gorse/).

## Configuration

Everything is environment-driven — no code edits, no config class to
instantiate. Vars marked ⚙ are read once at process start.

| Variable | Default | What it controls |
|---|---|---|
| `DATABASE_URL` (or `CINE_REC_DATABASE_URL`) | — | the PostgreSQL DSN (required) |
| `CINE_REC_SCHEMA_MAP` | off | path to a JSON **table-name map** (below) |
| `CINE_REC_TABLE_<NAME>` | off | per-table override, e.g. `CINE_REC_TABLE_TMDB_MEDIA=app_media` (wins over the file) |
| `CINE_REC_AUTO_INIT` | off | `1` = apply the schema on serve boot, idempotent |
| `CINE_REC_POOL_SIZE` | 20 | asyncpg pool `max_size` (small pools dominate cold latency) |
| ⚙ `CINE_REC_USER_SEEDS` | 20 | how many top-weighted titles drive `recommend_for_user` (lower = faster cold requests, leaner lists) |
| `CINE_REC_PORT` / `CINE_REC_HOST` | 8000 / 0.0.0.0 | for `cine-rec serve` and the Docker image |
| `CINE_REC_MAX_LIMIT` | 100 | ceiling for the `limit` query param (`/similar`, `/by-text`, `/for-user`) |
| ⚙ `CINE_REC_EMBEDDING` | `original` | embedding column/space (`CINE_REC_EMBEDDING=minilm` → `embedding_minilm`) |
| ⚙ `CINE_REC_COSINE_BLEND` | — | blend several embedding columns (`col:weight,col:weight`) |
| ⚙ `CINE_REC_SCORER` | heuristic | `learned` = fitted weights (bundled, or `CINE_REC_WEIGHTS`) |
| ⚙ `CINE_REC_WEIGHTS` | bundled | path to your own fitted artifact (`eval/tune_weights.py`) |
| ⚙ `CINE_REC_SCORING_RS` | `1` | the optional compiled core: `1` (default) uses the Rust scoring/service extension when importable, `0` forces pure Python. A missing or broken extension always degrades silently ([docs/performance.md](docs/performance.md)) |
| `CINE_REC_ENCODER` | — | `module:function` providing `/by-text` embeddings |
| `CINE_REC_REDIS_URL` | off | Redis result/history cache (falls back to in-process) |
| `CINE_REC_IMPRESSION_SECRET` | random | fixed secret for feedback tokens — **set it when running more than one worker/replica**: each process otherwise signs with its own random secret, so tokens minted by one worker fail in another (a startup warning fires while unset) |
| `CINE_REC_CORS_ORIGINS` | off | comma-separated allow-list |
| `CINE_REC_API_KEYS` | off | comma-separated API keys — when set, every `/v1/*` data route requires `X-API-Key` or `Authorization: Bearer`; `/health` stays open. For anything richer, inject your own FastAPI dependency via `create_app(auth_dependency=...)` |
| `TMDB_API_KEY` | — | behavioral-graph sync (`ingest/`, `tmdb_recs.py`) |
| ⚙ `CINE_REC_SYNC_MODE` | `blocking` | on-demand TMDB sync for a cold seed: `blocking` awaits the fetch inline (the behavioral channel is part of that first answer); `background` answers immediately from the other channels and warms the seed fire-and-forget for the next press. For long-lived hosts (serve, an in-process bot) — a one-shot `asyncio.run` context may tear the loop down before the sync lands. Per-request `sync_mode=` overrides both calls |
| `CINE_REC_LAYERS` | off | comma-separated names of the layers to enable — features, recall channels and reranks added from outside the core ([docs/layers.md](docs/layers.md), provisional). Nothing loads unless it is named, and with none enabled no answer changes |
| `CINE_REC_LAYER_PATHS` | off | layers as files: comma-separated `path.py:NAME` |
| `CINE_REC_LAYERS_CONFIG` | off | JSON file with a section per layer: `timeout_ms`, `weights`, `config`, `db_role` |
| `CINE_REC_LAYERS_STRICT` | `1` | `0`: a layer that cannot load is warned about and skipped, instead of stopping the startup |
| `CINE_REC_LAYERS_AUTO_MIGRATE` | off | `1`: apply the layers' pending migrations at startup |
| `CINE_REC_LAYERS_BUDGET_MS` | 40 | what the layers' hooks may take together per request |
| `CINE_REC_CAST_TOP_N` / `CINE_REC_CREW_JOBS_EXTRA` | 5 / — | how deep the ingest's credits go, for a layer that needs more than the scorer reads ([docs/data.md](docs/data.md)). No score changes |
| ⚙ `CINE_REC_USER_TILT_ALPHA` / `CINE_REC_EXPLORE_SHARE` / `CINE_REC_SKIP_DECAY` / `CINE_REC_SKIP_DECAY_FLOOR` / `CINE_REC_USER_VECTOR_MAX_AGE_HOURS` | 0.15 / 0.12 / 0.9 / 0.05 / 24 | personalization tuning (`SKIP_DECAY_FLOOR` = the lower bound repeated skips can never push `w_item` past) |

### Bring your own tables

Every table and view the engine (and the ingest loader) touches has one
logical name — all 41 are listed in `cine_rec_engine/tables.py`
(`LOGICAL_TABLES`). Point them at your own names with a JSON map:

```json
{ "tmdb_media": "app_media",
  "user_watches": "app_schema.user_watches",
  "user_watch_events": "app_events" }
```

```bash
CINE_REC_SCHEMA_MAP=/etc/cine-rec/tables.json cine-rec serve
```

Rules: physical names are lower-case identifiers, optionally
schema-qualified; unknown keys are rejected with the valid list; and an
explicitly mapped table that doesn't exist **fails startup loudly** — a
misconfigured map must never look like "no recommendations" (missing
default-named tables keep the usual graceful degradation instead).

Names map; **columns stay the contract**. If your existing table has
different column names too, write one thin view with aliases — the
§6 compatibility views in `docs/schema.sql` are exactly this pattern
and the reference for the shape each logical name expects.

## Why another recommender

| | Hosted rec APIs | Collaborative-filtering stacks | **Cine Rec Engine** |
|---|---|---|---|
| Works on day one (no user base) | ✅ | ❌ cold start | ✅ content-based |
| Your data stays yours | ❌ | ✅ | ✅ |
| Needs users' rating matrix | ❌ | ✅ | ❌ — metadata + your event table |
| Explainable per-title | partial | partial | ✅ 28 named features |
| Runs offline / on-prem | ❌ | ✅ | ✅ one Postgres |
| Embedding models included | — | — | ❌ **bring your own** (see below) |

The engine separates **recall** (SQL: genres, keywords, cast, crew,
companies, networks, collections, cached TMDB behavioral recs, optional
pgvector KNN) from **ranking** (a weighted sum over 28 features, with
published weights fitted for 22 of them) from **models** (your embedding encoders —
deliberately not shipped).

## Measured against baselines

On the bundled 830-title demo catalog with a 160-pair consensus
judgment file (`eval/judgments.jsonl`, regenerated anytime by
`eval/build_judgments.py`, scored by `eval/eval.py`; **a regression
gate, not a power claim** — every pair is included only when two
independent methods already agree it is obvious: a structured-metadata
rule AND the embedding space):

| method | pairwise acc. | NDCG@10 |
|---|---|---|
| TMDB similar (behavioral graph) | 0.88 | **0.78** |
| MiniLM cosine over overviews | **0.99** | 0.26 |
| **this engine (learned 22-feature scorer)** | 0.88 | 0.34 |

Full honesty: single-signal baselines score high here BY CONSTRUCTION —
half the inclusion rule is cosine agreement and the goods sit in the
TMDB graph's head, so each corresponding baseline aces its own half.
The file exists to gate regressions: CI fails if the engine drops
below pairwise 0.75 / NDCG@10 0.28 (`--min-pairwise --min-ndcg`),
floors set measured-minus-margin. On the old 10 hand pairs the spread
was similar; the expanded file trades discriminator power for
regression coverage across genres, decades and both media.

Honest caveats: the pool is small (830 titles, recommendation-closed,
with bundled MiniLM embeddings — `demo/data/`), recall runs in the same
same-medium mode the production deployment uses, and the judgments are mechanically
generated consensus, not human taste. Bring your own judgments file —
the harness is in the repo. The same gates run on a laptop via
`make test-integration` (throwaway pgvector + the live CI-class suite).

### The external benchmark: MovieLens ground truth

For a check that owes nothing to this repo's own rules, there is a
public, fully reproducible benchmark over
[MovieLens](https://grouplens.org/datasets/movielens/) ratings
(`eval/ml_judgments.jsonl` — 150 seeds, 2.25M pairs; derivation and
one-command repro in [docs/benchmark.md](docs/benchmark.md)), scored on
a 3,636-title catalog bootstrapped from the benchmark universe:

| method | pairwise acc. | NDCG@10 | coverage@10 |
|---|---|---|---|
| TMDB similar (behavioral graph) | 0.02 | 0.06 | 0.18 |
| MiniLM cosine over overviews | 0.60 | 0.03 | 0.28 |
| popularity (vote_count) | **0.96** | **0.16** | 0.00 |
| keywords Jaccard | 0.33 | 0.03 | 0.27 |
| **this engine** | 0.45 | 0.05 | 0.26 |

> **Known measurement bias:** these numbers include the seed title
> itself in each candidate ranking. The seed is by definition a title
> the user rated highly, so methods that rank popular titles higher
> (especially the popularity baseline's 0.96) get an artificial boost
> from matching the seed against itself. Excluding seeds would lower
> the baselines significantly (~30% for popularity). The engine's
> number is less affected (it already excludes seeds in production
> via the recall filters, but the eval harness doesn't). Re-running
> with seed exclusion is a planned follow-up.

Read it honestly: the ground truth here is *mass agreement* (movies
the seed's lovers loved vs. disliked), and **popularity dominates that
by construction** — note its coverage 0.00: the same block every seed,
exactly the failure mode list diversity exists to avoid. TMDB's own
graph actively ranks famous-but-disliked titles (0.02). The engine
sits between: it optimizes *taste similarity* (auteur signals,
keywords, plot — the demo-eval table above is its home ground), not
mass agreement, and it refuses to trade list diversity for accuracy.
Two different questions, two different winners — both tables are
published, and neither is hidden.

## Feature highlights

- **Multi-seed blending** — one title or a thousand; per-seed weights;
  movie/series ratio follows the seed mix (90/10 cap so a minority is
  never silenced).
- **Saga-aware** — collection members chain: watched *Rocky I* → recommends
  *Rocky II*, not *Rocky I* again. Whole-saga watchers graduate out.
- **Per-user personalization** — `recommend_for_user()`: raw watch
  events → per-title weights (completion, series depth, recency,
  engagement) → a normalized user vector (rebuilt automatically when
  stale — no cron needed) → an ANN recall channel through the
  same LTR scorer, with watched/rated/disliked hard-filtered.
  See `docs/personalization.md`.
- **Auteur recall** — director/writer/composer/DP channels with decay
  (someone's 8th film matters less than their 2nd).
- **Popularity guardrails** — vote floors per media type kill
  "high rating, 12 votes" noise; an action-popularity leak term keeps
  Marvel out of every list.
- **MMR diversification** — optional re-rank so one franchise doesn't
  take five consecutive slots.
- **Deterministic or noisy** — `randomness=0.0` is reproducible; dial it
  up for exploration without burying the top-3.
- **Degrades gracefully** — no embeddings? no TMDB rec cache? no Redis?
  Those channels switch off; the rest of the engine keeps working.
- **Extensible by layers** — features, recall channels, data and
  reranks join from outside the core, each under a budget and a circuit
  breaker that switch it off rather than fail a request. None is
  enabled by default ([Layers](#layers)).

## The published weights

`cine_rec_engine/weights.json` — 22 features fitted with pairwise
logistic regression (thousands of curated pairs). Opt in with
`CINE_REC_SCORER=learned`; features the artifact doesn't cover keep
their heuristic coefficients (partial application). A few, to set the
scale:

| Feature | Weight |
|---|---|
| `tmdb_rec_decay` (behavioral signal, rank-decayed) | 13.74 |
| `composer_match` | 5.54 |
| `cosine_sim` (overview embedding similarity) | 5.13 |
| `keyword_sim` | 4.35 |
| `writer_match` | 4.08 |
| `director_match` | 3.50 |
| `shared_collection` | 2.51 |
| `medium_mismatch` (movie↔tv penalty) | −0.52 |

Also in the repo: the evaluation harness and the demo judgments. Not
included: the larger labeled training sets the weights were fitted on and
the optional narrative-tag enrichment — the fitted coefficients
themselves are published in full.

Alongside the weights, five **tuned encoders** for the embedding recall
channel are published on Hugging Face (`cine-labs/…`, sha256-pinned in
[`models/MANIFEST.json`](models/MANIFEST.json)) — one command fetches one
and embeds your catalog; bring-your-own encoders still work. See
[`models/README.md`](models/README.md).

### Fit your own

The same schema is a self-service contract. Collect preference judgments
in the public format — one line per seed with the titles that should
rank above and below (shape: `eval/judgments.jsonl`) — then:

```bash
python eval/tune_weights.py --dsn postgresql://... \
    --judgments mine.jsonl --out my-weights.json
python eval/eval.py --dsn postgresql://... --judgments mine.jsonl   # sanity gate
CINE_REC_SCORER=learned CINE_REC_WEIGHTS=/abs/my-weights.json cine-rec serve
```

The fit is deterministic pairwise logistic regression anchored to the
heuristic prior (L2 on the distance from it), the holdout split is whole
seeds, and the report compares against the heuristic baseline — you see
whether your judgments actually earned each weight move. Small sets
overfit; treat big moves with suspicion. (The bundled demo judgments are
mechanical consensus, not taste: the heuristic already aces them, and
the honest fitted result there is +0.000.)

With `--tune-blend` the same judgments also fit **how the ensemble mixes
your embedding columns** (the blend behind `CINE_REC_COSINE_BLEND`):
vector-typed `embedding_*` columns are discovered on your fact tables,
the fit runs over one feature per column, and the artifact carries a
`cosine_blend` section applied at load time (the zero-code-change
alternative — the printed env line — works too). Needs at least two
embedding columns; the holdout evaluates the deployed shape exactly
(renormalized average over the seed's columns, text-overlap fallback
for pairs missing one).

## Layers

Features, recall channels, reranks and vector spaces can join the engine
from outside it. A layer is a Python package — or a single file — that
the engine loads by name and calls under a budget and a circuit breaker;
the core's 28 features, its weights and its golden vectors stay as they
are, and with no layer enabled nothing runs and no answer changes.

```bash
# with DATABASE_URL set, as above:
CINE_REC_LAYERS=same_language \
CINE_REC_LAYER_PATHS=$PWD/examples/layers/same_language/same_language/layer.py:LAYER \
  cine-rec layers explain 27205 155     # the layer's feature on one pair, next to the core's
```

[`examples/layers/same_language/`](examples/layers/same_language/) is
the smallest layer there is, and `cine-rec layers new <name>` writes a
project to start from, with the engine's contract as its tests.

```bash
cine-rec layers list            # what this process can reach, and what CINE_REC_LAYERS turns on
cine-rec layers check           # the startup validation, without a server
cine-rec layers migrate [name]  # a layer's own tables, never the catalog's
cine-rec layers build [name]    # its build jobs, in dependency order
```

A layer can also live behind an HTTP endpoint (`RemoteLayer`), with
none of its code in the engine's process. `/health` lists each enabled
layer as `ok` or `degraded`, `/metrics` counts every hook's outcome,
`eval/tune_weights.py --layers` fits a layer's feature weights next to
the core's, and `benchmarks/bench_e2e.py --layers` measures what each
hook costs.

[docs/layers.md](docs/layers.md) is how to enable, configure and write
one; [docs/rfc-layers.md](docs/rfc-layers.md) is why it is shaped as it
is. The layer API is
[provisional](docs/stability.md#provisional-the-layer-api). With no
layer enabled every answer is the one 1.3.1 gave, apart from the fixes
in the [changelog](CHANGELOG.md) — `tests/test_compat_v1_3_1.py` checks
it against values recorded from the v1.3.1 tag.

## Feeding it data

Bring a local TMDB mirror — the built-in `ingest/` loader builds it from
TMDB's official daily ID exports (`python -m ingest.cli bootstrap`, then a
daily `refresh` off `/changes`; `en-US` only, adult-filtered, one API call
per title, upserts by key). The catalog schema splits movies and TV into
two fact tables with independent id spaces — exactly like TMDB — with
compatibility views serving the engine unchanged. `docs/data.md` has the
full contract. For user data, feed `user_watch_events` from your player
(`docs/personalization.md`). Already recording events in your own
tables? Rename, don't re-plumb — the [table map](#bring-your-own-tables)
above points the engine at your names with zero code changes.

## Repo layout

```
cine_rec_engine/    the engine (recall · scoring · ranking · weights)
  similar/          find_similar as ten stages, one module each
  layers/           the layer API: registry, runtime, storage, the contract kit
ingest/             built-in TMDB mirror loader (bootstrap + daily refresh)
demo/               one-command demo: 830 bundled titles, no API key
deploy/             self-host compose: env knobs + optional table map
examples/gorse/     Gorse External Recommender compose + sync
examples/layers/    a layer of one feature — the smallest there is
eval/               pairwise/NDCG harness + the demo judgments + the public tuner
benchmarks/         scoring hot loop, end-to-end and personalization benchmarks
models/             embedding sidecar — YOUR encoders plug in here
docs/schema.sql     canonical split schema (movies | tv) + engine views
docs/user_data.sql  user layer: events, feedback, stats, vectors
docs/data.md        one-call ingest, filters, rate limits, acceptance rule
docs/personalization.md  w_i formulas, user vectors, recommend_for_user
docs/layers.md      what a layer adds, how to enable one, how to write one
docs/rfc-layers.md  the layers' design of record
examples/           runnable snippets
tests/              offline unit tests (no DB needed)
```

## Requirements & support

- Python ≥ 3.10, PostgreSQL ≥ 14, asyncpg
- Optional extras: `pip install ".[pg]"` (pgvector — KNN recall),
  `".[redis]"` (result + history caching), `TMDB_API_KEY` (behavioral
  rec sync), sentence-embedding encoders (KNN + cosine features)

## Performance

Measured on the synthetic 25k-title benchmark (`benchmarks/bench_e2e.py`,
PostgreSQL 16, 2-core container, cache off, fresh DB per run):
**cold single-seed ≈ 48 ms pure Python / 47 ms with the optional Rust
extension · warm (cache) 0.3 / 0.2 ms · 5-seed ≈ 89 / 74 ms**. The
scorer runs ~37k (seed, candidate) pairs/second/core in pure Python
with outputs within 1 float ULP of the reference implementation
(golden-vector tests); `benchmarks/bench_scoring.py` reproduces the
hot-loop number without any database. Full numbers, the HTTP-overhead
measurement, and the compiled-extension wheel policy:
[docs/performance.md](docs/performance.md).

Personalized rows (`recommend_for_user`, 15–18 weighted seeds, same
catalog plus embeddings + HNSW, `benchmarks/bench_personalization.py`):
**first request ≈ 0.5 s** (includes the inline vector rebuild; once per
freshness window) · **repeat request ≈ 60–75 ms** (result-cache hit;
the ANN query is skipped when the list is cached — what remains is a
handful of small per-user reads, seeds/watchlist/freshness
probe/exclusions/saga filters, prefetched in parallel with the cache
read) · **cold, other users ≈ 0.3 s median**. On a cold request the
genre and KNN channels fire per seed while the TMDB-recs and auteur
channels run as ONE batched query per channel for all seeds (per-seed
rank order and caps preserved exactly) — size the connection pool
`max_size ≥ 20` or the queue dominates: at `max_size=10` cold requests
measured ~3× slower than at 25. The vector
recalls are ANN-indexed (hnsw/ivfflat on your embedding column); without
an index they degrade to a table scan but still work. Keep the
`tmdb_movies_collection_idx` partial index from `docs/schema.sql` in
place — the saga filter pass needs it to stay off a catalog scan.

## Related projects

**[cine-rec-person-dna](https://github.com/cine-labs/cine-rec-person-dna)** —
a separate Python package that builds quality, taste and character
profiles for every director, actor and crew member from the same
catalog: a Bayesian rating with lift and consistency, genre and theme
taste, tone, style axes, a collaboration graph, and each director's
"kindred" directors. It reads the catalog tables without changing them
and writes only to its own `ext_person_dna` schema; the one optional
extra is an `embedding_crew` column on the catalog, which can serve as
an embedding space for `find_similar` —
*similar by the people who made it*. No change to the engine is needed.

## Roadmap

See [ROADMAP.md](ROADMAP.md) — history-based personalization shipped in 0.3–0.4; on-demand user vectors + the HTTP API/Docker service in 0.10, then controlled personalized item-to-item; layers in 1.4. Every release is in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) — engine code and the fitted weights.
TMDB metadata itself is © TMDb — the engine never redistributes it.
