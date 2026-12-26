# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Fixed
- A movie and a series that share a TMDB id keep their own data. The
  enrichment queries matched composer, cinematographer, cast, keywords,
  companies, networks, collection and language by the bare id, so movie
  69557 was scored with the people and keywords of tv 69557 whenever the
  catalog held both — even when only one of them was a candidate. Every
  lookup is now by (id, media_type), and so are the explain tools, the
  layers' contract kit and the weight tuner. The genre and auteur
  channels no longer drop one of two such titles. A title whose id is
  not shared scores as before.
  **Before upgrading** a catalog of your own tables: `media_type` has to
  be right on the crew, cast, keyword, company and network rows, since a
  row labelled with the other medium is no longer found by its id. A
  column added later with a default of 'movie' can hold such rows for
  series. To count them among the keywords (likewise for the others):

  ```sql
  SELECT count(*) FROM tmdb_media_keywords k
  JOIN tmdb_media m ON m.id = k.media_id AND m.media_type = 'tv'
  WHERE k.media_type = 'movie'
    AND NOT EXISTS (SELECT 1 FROM tmdb_media x
                    WHERE x.id = k.media_id AND x.media_type = 'movie');
  ```
- The same two titles keep their own embedding. The batched cosine query
  answered by the bare id, for candidates and for seeds, so of a movie
  and a series that share one both got the similarity of whichever row
  came last. It is measured by (id, media_type) now, in the engine's
  space and in one on a layer's own table.
- `find_similar(seed_vectors=...)` is used. The batched cosine query read
  the seed's embedding from the catalog only, so a given vector counted
  for nothing — and for a seed that has some of the blend's columns it
  took the similarity of every candidate away, since the given column
  had no pairs. The similarity of every candidate to that seed is now
  measured from the given vector, instead of the stored one and also when
  the seed has no row in the catalog. A vector of the wrong dimension is
  dropped alone, with a warning. The KNN channel still searches by the
  stored vector. A request without `seed_vectors` scores as before. The
  Rust service takes no `seed_vectors`.
  `/by-text` with an encoder sends one, so its scores change. That is not
  an improvement to count on: over 60 queries on the demo catalog, the 20
  nearest titles had 3.93 places in the top 20 on average, from 3.72, and
  the title the text came from was there 42 times, from 43. The encoder's
  own nearest titles join after the similarity step and still get none.
- The first two fixes are in the Rust crates too, with
  two parity cases on a movie and a series that share id 69557. The Rust
  side also matches cinematic tags on (id, media_type) when the table
  carries the column, as Python has since 1.4.0, and the auteur channel
  keeps the query's order between equally popular titles.
- `eval/tune_weights.py` hands a layer's features the overview cosine it
  measured; they were always given 0.
- The pre-commit hook is found: its file is now `.pre-commit-config.yaml`.
- README: the scorer has 28 features, 22 of them with learned weights.
- The `discover` row of `/v1/page` showed two titles at most, without a
  `tmdb_id`: its titles came with an `id` only, so all movies counted as
  one title, and all series. They carry `tmdb_id` and `rating` now, like
  the other rows.

### Changed
- `find_similar([(155, "movie"), (155, "tv")])` is two seeds. The request
  kept one media type per id, so the pair became the series twice. The
  list is now balanced between both, each has its own scores, and a
  weight by id in `seed_weights` applies to both. The cache keeps the
  per-seed scores by "<id>:<media_type>".
- On a version tag, the PyPI release, the container image and the Rust
  wheels each wait for both test workflows, Python's and Rust's, to pass
  on the tagged commit.
- The cache format version is 6: entries of 1.4.1 are not read, so no
  score from before the fixes above is served after an upgrade.
- A recall channel, the overview cosine or the outside candidates that
  fail are logged as a warning (they were a debug line), and the list is
  cached for a minute instead of an hour. Only a failed layer shortened
  it before.
- **Session filters apply to every candidate.** The rows a caller brings
  (`extra_candidates`, `extra_factory`) joined after the filters had run,
  so `/v1/by-text?exclude_genres=27` could answer with horror. The gems
  and trending rows of `/v1/page`, and the popularity fallback of
  `/v1/by-text`, read only the years; they read the genres and the
  runtime too. An outside row that is not in the catalog cannot be
  checked, and a request with filters leaves it out.
- `/v1/page` hands its filters to the `top_picks` and `discover` rows too;
  they ignored them. `recommend_for_user` takes `filters`, as
  `find_similar` does. A candidate without a `media_type` is a movie for
  the filters, as everywhere else, and is no longer always left out.
- **Session filters that fail are an error.** When the filter query
  failed, `find_similar(filters=...)` returned the unfiltered list, so a
  request for "no horror" could get horror. `queries.FilterUnavailable`
  (a `RuntimeError`) is raised instead, and the HTTP routes answer 503;
  the page's filtered rows and `/v1/by-text` do the same. Requests
  without filters are not affected. Neither is a page row or a text query
  on a catalog of one medium: the side that is not installed is empty.
- A row of `/v1/page` whose read fails is a warning, marks the page
  `degraded` and is not cached. It was an empty row, kept for ten
  minutes. A page whose user's top genres cannot be read is degraded
  too.
- `/v1/by-text` is `degraded` when the encoder, the vector recall or the
  popularity fallback fails. No encoder, or no embedding column, is the
  documented fallback and is not.
- The Rust crates follow: two seeds that share an id, `degraded` in the
  compute result, and an error for filters that cannot be read. A failed
  overview cosine there degrades the answer, where it failed the request.
- An error while attaching the vector codec counts as "pgvector is not
  installed" only when it says so. A lost connection there is a failure
  like any other.

### Added
- `find_similar_detailed`, on the service and in
  `cine_rec_engine.find_similar`: the arguments of `find_similar`,
  answering `(results, degraded)`. `find_similar` still returns the list.
- A `degraded` field in the answers of `/v1/similar`, `/v1/by-text`,
  `/v1/for-user` and `/v1/page` (true for a page that lost a row too).
- `vectors_off` in `/health` and `cine_rec_vectors_off` in `/metrics`:
  the embedding columns, or pgvector itself, that the engine found
  missing. This is one warning in the log and does not mark answers
  degraded or fail the probe.
- `scoring.semantic_similarity_by_key(pool, seeds, candidates)`: the
  batched cosine by (id, media_type). `semantic_overview_similarity_batch`
  keeps its signature and its answer by bare id.
- `queries.enrich_by_key(pool, keys)`: the enrichment by
  (id, media_type). `enrich_candidates_batch` keeps its signature and
  its answer by bare id; its docstring says what that cannot hold.
- `queries.fetch_cinematic_tags` rows carry `media_type` when the match
  was on it.

## [1.4.1] — 2026-12-21

A patch release: a movie and a series that share a TMDB id are no
longer merged into one candidate, and importing the package no longer
writes to the log. Outside an id collision every answer is 1.4.0's.

### Fixed
- A movie and a series that share a TMDB id are two candidates. The
  recall merge, the caller's extra candidates and the seed guard keyed a
  title by its bare id, so tv 155 collapsed into movie 155 (whichever a
  channel returned first), and a seed's id kept the other medium's title
  out of its results. Candidates are now keyed by (id, media_type)
  through the whole pipeline, in Python and in the Rust service: the
  pool and its dedup, the KNN and cosine similarities, the per-seed
  scores, the per-user pass (seed guard and saga block) and the layer
  rerankers. A seed given with its media type (`(155, "movie")`, or a
  request-wide `media_type`) guards that one title; a bare seed id still
  guards the id in both media. Outside a collision every answer is
  1.4.0's; `tests/test_compat_v1_3_1.py` pins the one recorded case that
  changes (a new row: tv 155).
- The cache stores the per-seed scores keyed `"<id>:<media_type>"`, so
  re-weighting a cached list by `seed_weights` keeps a movie and a
  series that share an id apart. The cache format version is now 4:
  entries written before are not read.
- Importing the package writes nothing to the log. When the Rust
  scoring extension was not active, `import cine_rec_engine` logged
  "rust scoring not active" at INFO, and loguru's default sink printed
  it to the caller's stderr. The reason is now kept in
  `cine_rec_engine.service.SCORING_RS_REASON`, and the server logs the
  scoring backend once, at INFO, when it starts
  (`scoring_backend()`). `tests/test_import_quiet.py` imports every
  module in a fresh interpreter and checks that no record is written.

## [1.4.0] — 2026-12-21

Layers: features, recall channels, Enrichers, Rerankers and embedding
spaces can join the engine from outside it (provisional API,
`docs/layers.md`). With no layer enabled every answer is 1.3.1's,
apart from what Fixed and Changed list below;
`tests/test_compat_v1_3_1.py` checks it against values recorded from
the v1.3.1 tag.

### Added
- `/metrics` reports one latency histogram per `find_similar` stage
  (`cine_rec_stage_runs_total`, `cine_rec_stage_ms_sum`,
  `cine_rec_stage_ms_bucket`), so the cost of each stage is visible.
- The layer API, provisional (`cine_rec_engine.layers`; design in
  `docs/rfc-layers.md`): `Layer`, `FeatureProvider`, `RecallChannel`,
  `Enricher`, `Reranker` and `EmbeddingSpace`, a registry behind the
  explicit list `CINE_REC_LAYERS`, a JSON config file
  (`CINE_REC_LAYERS_CONFIG`), layers given in code
  (`RecommendationService(layers=[...])`, `layers.register()`) and from
  files (`CINE_REC_LAYER_PATHS`). `initialize` validates every enabled
  layer and stops on one that was enabled explicitly and fails;
  `CINE_REC_LAYERS_STRICT=0` warns and skips it instead.
- Layer hooks run under budgets, with a circuit breaker per layer and
  hook (`cine_rec_engine/layers/runtime.py`). `/metrics` counts every
  hook's outcome per layer (`cine_rec_layer_calls_total`,
  `cine_rec_layer_ms_sum`); `CINE_REC_LAYERS_BUDGET_MS` sets what the
  layers may take together per request (default 40) — the time the hooks
  themselves take, never the engine's own work between them. On the
  request path a layer's database access is read-only: `ctx.pool` and
  `ctx.fetch` run each statement in a READ ONLY transaction with a
  statement timeout.
- `FeatureSpace` (`cine_rec_engine/layers/features.py`): the 28 core
  features plus those of the enabled layers, in a fixed order — the layer
  order in `CINE_REC_LAYERS`, then the spec order inside each layer. The
  score of a pair is the core score plus Σ w·f over the extension. An
  extension weight comes, highest first, from the learned weights file,
  the layer's `weights` in the config file, or `FeatureSpec.default_weight`.
  The weights file accepts dotted names and a `"layers": {"name":
  "version"}` field. The core's weights, names and golden files do not
  move, and with no layer enabled no addition runs.
- Enrichers run in the pipeline (`cine_rec_engine/layers/hooks.py`):
  scope `seed` and `both` in stage 3 over the seeds, scope `candidate`
  and `both` in stage 6 over the final pool — one call per request with
  every key together. What they return is written under `ext[layer]`; a
  result row carries it as `row["ext"]`, except the keys a
  FeatureProvider reads (those are scoring input and stay out of the
  result list and the cache). A failing Enricher leaves its keys
  missing and changes nothing else.
- FeatureProviders run in stage 7: one `compute_batch` per provider
  over the whole (seeds × candidates) matrix, under the budget (in a
  worker thread with `offload=True`). Values are clipped to the spec's
  declared range and NaN becomes 0; a wrong shape is a failure of the
  layer and its features score 0. What the providers add to each pair is
  summed once, with the genre gate applied, and the core loop adds one
  number per pair. `PairInputs` hands a provider the overview similarity
  per pair and, when it sets `needs_core_vector`, the 28 core values;
  `PairwiseFeature` builds a provider from one function per pair. A
  provider whose feature weights are all 0 is not computed: it cannot
  change a score.
- Recall channels run in stage 4, in parallel with the engine's four
  (`RecallChannel.recall(seeds)`): one list per seed of keys — a
  `Recalled`, a `(key, score)` pair or a bare key — which the engine
  completes with one query (`hydrate_candidates`), so a layer returns
  keys and never the columns of `tmdb_media`. A channel's rows join the
  merge after the core's, in its `order`; the core's row wins an id that
  both recalled. With `gate_exempt` a row carries
  `via = "ext:<layer>.<name>"` and passes the genre gate, as the
  engine's own curated rows do. The prefilter runs its selection on the
  core rows unchanged and then seats up to 30 rows per layer channel
  that pass the rating floor (`RECALL_RESERVE`). A channel that fails or
  answers in a wrong shape adds nothing and is counted under
  `channel:<name>`.
- Rerankers run: `stage="pre_cache"` in stage 8, among the engine's own
  four steps by `order` (the steps are `CORE_RERANK_PARTS`), and
  `stage="post_cache"` in stage 9 — after the per-user pass and before
  the limit, on a cache hit as on a fresh compute, since what they do
  is never stored. A reranker is handed copies of the rows and the list
  it returns replaces them; one that returns a row it was not handed, a
  row twice over or a score that is not a finite number is a failure of
  shape, and the list stays as it was. `replaces` makes a `pre_cache`
  reranker stand in for an engine step (`"core.mmr"`), in that step's
  place. A layer does not load when its reranker names no engine step,
  replaces from `post_cache`, or replaces what another enabled layer
  already does.
- Embedding spaces of layers (`cine_rec_engine/layers/spaces.py`): a
  layer declares an `EmbeddingSpace`, and a request selects it by its
  full name — `rec_model="<layer>.<key>"`, or
  `GET /v1/similar?model=<layer>.<key>`. It is not registered in
  `REC_MODELS`, so `/set_model` and the user-vector row are untouched
  (that row answers 400 for a layer's space). Selected, the KNN channel
  recalls in the space and the cosine feature is computed in it, with
  `cosine_weight` as that feature's weight (`None`: unscored). A column
  on the catalog's fact tables is read by the engine's own queries,
  exactly as a registered model's; a column on the layer's own table is
  read by two queries of its own (`spaces.knn`,
  `spaces.pair_similarity`), and the rows come from the catalog. At
  startup each space is checked against the database: a missing table
  or column, a column that is not a `vector`, or a dimension other than
  the declared one switches the space off with a warning — the layer
  still loads.
- Layer storage (`cine_rec_engine/layers/storage.py`, RFC §7): a layer
  declares `migrations()` — `Migration(id, sql)`, run in the order of
  their ids — and, for the tables the engine should know, `tables()`.
  Each is registered as `<layer>__<table>`: `{t_<layer>__<table>}` in
  SQL, `ext_<layer>.<table>` unless the schema map remaps it, and
  verified by `cine-rec check` like a core table. A layer's statements on
  the request path resolve that placeholder too. `cine-rec layers
  migrate` applies the pending migrations, each in one transaction, and
  records them in `cine_rec_layer_migrations`; a migration that ran and
  changed since is refused. At startup the engine checks instead — a
  layer with unapplied or changed migrations does not load — unless
  `CINE_REC_LAYERS_AUTO_MIGRATE=1`. `cine-rec layers migrate [name]`
  takes one layer; `cine-rec layers drop <name> --yes` removes a layer's
  declared tables and its record, and nothing without `--yes`.
- Build jobs (`cine_rec_engine/layers/jobs.py`): a layer's `jobs()` —
  `Job(name, run, depends_on)` — are run by `cine-rec layers build [name]
  [--full] [--job NAME]` in dependency order, and every run is recorded
  in `cine_rec_layer_jobs`. `run(pool, since, config)` gets the real
  pool, the layer's config, and `since`: the start of the job's own last
  successful run, so the next run sees what changed in between — `None`
  on a first run and with `--full`. A job that fails ends that layer's
  build there; two builds of one layer do not overlap.
- The cache knows the layers (`cine_rec_engine/layers/tokens.py`): with
  layers enabled the key keeps its `:v=3` and gains `:ly=<12 hex>` — a
  digest of every enabled layer's name, version, data token and config,
  and of the extension weights — so a layer's build, an upgrade or a
  changed weight empties the cache of its results by itself. The token
  is what a layer's `cache_token(pool)` returns, what its last build
  wrote; it is read at most once a minute per layer and kept in memory,
  and a read that fails or is slow keeps the previous one. A list that
  was computed while a layer failed, timed out or was skipped is stored
  for 60 seconds instead of an hour. With no layer enabled the key and
  the TTL are what they were.
- The why knows the layers (`cine_rec_engine/explain.py`):
  `explain_features` and `explain_contributions` take a `FeatureSpace`,
  and a layer's features follow the core's in the vector under their full
  names, with the labels of their specs. `explain_results` — the `why`
  and `why_scores` of `/v1/similar` and of a user's recommendations —
  runs the layers' Enrichers and providers over the list, so a layer's
  feature is among the reasons when it adds enough to be. A layer may
  write the line itself: `describe(seed, cand, feature)` replaces the
  label for that pair. With no layer enabled nothing changes.
- `cine-rec layers explain <seed> <cand> [--json] [--all]`: one pair,
  feature by feature — the core's 28 and the layers', each with its
  value, weight and what it adds, the genre gate's verdict and the two
  sums. A layer at weight 0, which a result list does not compute, is
  computed and shown here. A title is an id, or `id:tv`.
- `cine-rec layers list [--all] [--json]`: every layer this process can
  reach — given in code, installed as an entry point, or a file in
  `CINE_REC_LAYER_PATHS` — with where it comes from, whether
  `CINE_REC_LAYERS` turns it on, and its version and components for the
  ones it does. No database is opened, and a layer that is not enabled
  is not imported unless `--all` asks for it: installed is not enabled.
- `cine-rec layers check [--json]`: the startup validation without a
  server — discovery, each layer's `setup`, and whether its migrations
  ran. Every layer that would be skipped is reported with why, where a
  server in strict mode stops at the first; the exit code is 1 when one
  was.
- `/health` lists the layers: each loaded one `ok`, or `degraded` with
  the hooks a breaker has switched off, and each one skipped at startup
  with why. A layer never changes the probe's status code. `/metrics`
  adds `cine_rec_layer_loaded` per loaded layer and
  `cine_rec_layer_circuit_open` per hook switched off.
- `RemoteLayer` (`cine_rec_engine/layers/remote.py`): an HTTP endpoint
  as a layer, with none of its code in the engine's process. A manifest
  says what the endpoint serves — Enrichers, recall channels,
  FeatureProviders and Rerankers — and every hook call is one JSON
  request to it, under the same budget and breaker a local layer's runs
  under; a call the engine gives up on is taken off the wire too. At
  startup the endpoint's manifest is compared with the engine's copy: a
  different layer fails it, an unreachable one does not. No SQL, no
  request context and no user crosses the wire.
- The contract kit (`cine_rec_engine.layers.testing`): `LayerContract`,
  a base class a layer's own test suite inherits — `layer = LAYER` and
  nothing else. It checks that the layer is well formed and every
  `requires` key provided, that `compute_batch` returns its declared
  shape, in range and the same answer twice, that a channel answers a
  list per seed, an Enricher only the keys it was asked, a Reranker no
  row it was not given and a `pre_cache` one the same answer whoever is
  on the request, that the migrations apply and apply again as nothing
  (with a database), and that `compute_batch` stays inside its budget
  over 20 seeds × 150 candidates. `fixtures = "demo"` runs over the
  catalog's titles; `synthetic`, the default, needs no database, and
  there a layer can keep a golden file of its extension vectors.
- `cine-rec layers new <name> [--dir DIR]`: a layer project — a package
  with its entry point, a layer on `LayerBase` with one feature, a
  migration with a table of its own, the contract kit's tests and a
  README with the steps. It installs nothing and runs nothing.
- The public tuner fits the layers' features too
  (`eval/tune_weights.py --layers NAMES`; the default is whatever
  `CINE_REC_LAYERS` enables, `--no-layers` fits the core alone). It
  runs the layers' Enrichers and FeatureProviders over the judgment
  file's titles as the pipeline runs them, appends their features to
  every row after the public 22, starts each at weight 0 and writes it
  under its full name, with the layer versions — the artifact a server
  reads as it is. The report sets the fit beside the core fitted alone
  on the same split. `--tune-blend` and `--layers` take separate runs.
- `benchmarks/bench_e2e.py --layers NAMES [--build-layers]`: the layers
  load as a server loads them; in the one-shot database their
  migrations are applied with the schema and their tables dropped with
  it, `--build-layers` runs their jobs first, and the report says which
  layer loaded, what each of its hooks cost and which was skipped and
  why (exit code 1).
- The ingest keeps a configurable depth of credits:
  `CINE_REC_CAST_TOP_N` (default 5) and `CINE_REC_CREW_JOBS_EXTRA`
  (comma-separated crew jobs next to the five the scorer reads), for a
  layer that needs more than the leads. Read as each title is ingested; a
  value that is not a positive whole number is a warning and the default.
  No score changes — every query that feeds `cast_sim` takes the first 5
  by billing order, in Python and in Rust, and the other crew features
  read only their own jobs.
- `examples/layers/same_language/`: the smallest layer that changes a
  score, as a whole project — one feature read off the titles, the
  contract kit as its tests, a README with the steps. Nothing to migrate
  and nothing to build, so a name is all it takes to enable it:
  `CINE_REC_LAYERS=same_language`, with the package installed or
  `CINE_REC_LAYER_PATHS` pointing at its file. The demo's compose file
  shows the run.
- Documentation for all of it: `docs/layers.md` (what a layer adds, how
  to enable and configure one, its budgets, how to write one), the layer
  API as provisional in the stability policy, the ten-stage pipeline and
  the fourth write-disjoint layer on the architecture page, and the
  `CINE_REC_LAYERS*` variables in the README's table.
- A backward-compatibility suite against 1.3.1
  (`tests/test_compat_v1_3_1.py`, 36 tests), every expected value
  recorded by the same file running on the v1.3.1 tag: the 24
  `find_similar` snapshot cases give 1.3.1's rows, order and scores on a
  compute and on a cache hit, and read no layer table; every public
  module, function, class, method and constant of 1.3.1 is still
  importable and accepts every call it did, and so is every name a
  module only imported (`from cine_rec_engine.find_similar import
  MMR_LAMBDA`); `FEATURE_NAMES`,
  `HEURISTIC_WEIGHTS`, `weights.json`, the golden vectors and the
  `REC_MODELS` spaces are unchanged; every environment variable 1.3.1
  read is still read, with the same defaults; every HTTP route and query
  parameter is still there, none newly required, each answering with
  1.3.1's status and at least its fields; and the schema files are
  1.3.1's byte for byte. The three answers that change on purpose (under
  Fixed and Changed below) are pinned to what each entry says.

### Fixed
- `docker compose run --rm demo` stopped at the seed: `demo/seed.py`
  needs the pgvector codec to write the demo's embeddings, and the
  container did not install it. The demo seeds its 830 titles and runs to
  the end again.
- `eval/tune_weights.py` split its rows by seed against the wrong
  triplets whenever a judgment named a title the catalog lacks: a
  dropped row's triplet stayed in the list the rows were zipped with,
  so the holdout could hold another seed's rows, or nothing. Each row
  now keeps the triplet it came from.
- `benchmarks/bench_e2e.py` ran on import, and a run that failed after
  seeding left the schema behind. It runs under a `__main__` guard and
  cleans up whatever happens.
- `/by-text` answered every text query from the first one's cache
  entry: the virtual seed has the same id for every query, and the key
  did not carry the query. The key now digests the query and, with an
  encoder, its embedding.
- `explain` looked a seed and its candidates up by id alone, so a movie
  and a series sharing an id could read each other's crew. The lookup
  takes the media type, as the pipeline's own enrichment does; a seed
  the catalog lacks under that type falls back to what it has under the
  id, as before.
- Redis mode stored nothing. `get_cache()` handed the engine the raw
  client, which has no `set_nx`, takes no `ttl` and rejects dict values,
  so every write failed inside the callers' `try/except`. A JSON adapter
  with the engine's cache surface now sits in front of the client.
- Re-weighting a cached list by `seed_weights` returned an empty list:
  both cache backends are JSON, so the int keys of `raw_per_seed` came
  back as strings.

### Changed
- `find_similar` with a `user_id` and a `user_context` but no `exclude`
  runs no exploration, on either path. A cache hit used to explore where
  a fresh compute did not. Every in-repo caller passes `exclude=set()`
  and is unaffected.
- `tmdb_cinematic` lookups match on `(media_id, media_type)` when the
  table carries `media_type`, so a series no longer inherits the tags of
  a movie that shares its id. The shipped contract — no such column —
  behaves as before. The Rust service keeps the id-only lookup.
- `find_similar` is split into stage modules under
  `cine_rec_engine.similar` (`similar/pipeline.py` holds the flow).
  `cine_rec_engine.find_similar` keeps every name it exported — its own
  and the 24 it imported from `config`, `model_spaces`, `queries` and
  `scoring` — and the result lists are unchanged. Replacing one of the
  imported names on that module no longer reaches the pipeline: the
  stages import them where they live.

## [1.3.1] — 2026-11-10

### Fixed — CI
- No engine changes. `rust-wheels` builds one abi3 wheel per platform
  (Python 3.10 only) instead of a 16-job matrix whose skip-noop jobs
  could starve on macOS runners and fail a release run without
  affecting any artifact. Same published wheels, smaller queue.

## [1.3.0] — 2026-11-10

### Added — published tuned encoders
- Five tuned sentence encoders (BGE / MPNet / E5 / MiniLM families)
  published on Hugging Face under `cine-labs`, sha256-pinned in
  `models/MANIFEST.json`.
- `models/fetch_encoders.py` — fetch a pinned encoder (verifies the
  sha256 after download) and embed the whole catalog into
  `tmdb_media.embedding_<space>` in one command; honors the optional
  `tmdb_cinematic` enrichment template and the E5 query/passage
  prefixes. `pip install "cine-rec-engine[encoders]"` pulls the deps.
  On-demand download is the default: `embed` fetches a missing encoder
  automatically (already-downloaded encoders are never re-fetched);
  `CINE_REC_AUTO_FETCH=0` / `--no-fetch` keeps installs offline.
- The five spaces are registered in `REC_MODELS` (`bge`, `mpnet`,
  `mpnet_enrich`, `e5_enrich`, `minilm_tuned`) — selectable via
  `CINE_REC_EMBEDDING` / `rec_model=` like any existing space.
- `models/README.md` rewritten: quickstart, space-selection guide,
  canonical input format, base-model attribution.

## [1.2.0] — 2026-11-10

### Added — Gorse External Recommender support
- **`GET /v1/gorse/recommend/{user_id}`** — thin adapter that returns a
  raw JSON array of `{tmdb_id}:{media_type}` item IDs for Gorse’s
  QuickJS External Recommender script (cold start → `[]`).
- **`examples/gorse/`** — compose stack (Postgres + cine-rec + Gorse
  0.5.11), ready `gorse-config.toml`, bootstrap + sync scripts, README.
- **GHCR image** on version tags:
  `ghcr.io/cine-labs/cine-rec-engine:{version|latest}` (release
  workflow).
- Docs: [docs/gorse.md](docs/gorse.md), README “Integrating with Gorse”.

## [1.1.0] — 2026-11-03

### Added — non-blocking on-demand TMDB sync (first-press latency)
- **`CINE_REC_SYNC_MODE=background`**: the first press of a cold seed no
  longer waits for the TMDB fetch inside the answer. The engine serves
  immediately from the channels that don't need the behavioral graph
  (genre+popularity, KNN, auteur) and warms the seed fire-and-forget
  (same Redis fetch-lock, negative cache, and per-seed timeout as the
  inline path); the next press finds the channel active. The behavioral
  channel degrades to empty for that one answer — exactly the documented
  behavior for a seed with no TMDB key. The default stays `blocking`
  (the historical inline await), and `serve` drains in-flight warm-ups
  (bounded) on shutdown. Per-request `sync_mode=`/`sync_mode` overrides
  on `find_similar` and `recommend_for_user`; invalid values fail
  loudly at boot/request (the `env_choice` config contract).

## [1.0.0] — 2026-11-04

### Breaking
- **The bare pre-1.0 HTTP aliases are removed.** `/similar`, `/page`,
  `/by-text`, `/feedback`, and `/for-user/{id}` — deprecated aliases of
  the `/v1/*` routes since 0.14.0 — now return 404, exactly as
  `docs/stability.md` promised. `/v1/*` are the only data paths, and
  the OpenAPI spec no longer lists the aliases. Migrate by prefixing
  the five data routes with `/v1`.
- **Hebrew genre labels no longer normalized.** The `GENRE_LABELS_EN`
  mapping (27 Hebrew→English genre translations) is removed from both
  the Python engine and the Rust scoring extension. Genre labels are
  now used as stored — the ingest pipeline syncs `genre/list` with
  `language=en-US`, making canonical English labels the contract (see
  `docs/data.md`). Catalogs with Hebrew genre labels should re-sync
  genres via the standard pipeline.
- **The embedding-space registry ships only public entries.** Spaces
  tied to one deployment's private encoders no longer resolve —
  `model=` / `vector_space=` values that named them now return 400.
  The registry keeps `ensemble`, `original` (the base `embedding`
  column), and `minilm` (the public reference encoder); registering
  your own space is a one-line entry in `model_spaces.REC_MODELS`
  (name → column; see `models/README.md`).

### Added — the optional compiled engine core
- An optional Rust extension (`_scoring_rs` + `_service_rs`) now ships
  alongside the pure-Python engine: the scoring hot loop, the recall
  fan-out, and the per-user passes run in Rust, with output parity
  locked by golden-vector and live-parity harnesses (`rust/`). The
  pure-Python implementation remains the reference implementation and
  the universal fallback — a missing, broken, or version-mismatched
  extension degrades silently, and `CINE_REC_SCORING_RS=0` forces the
  pure path. Measured effect and the full wheel policy:
  `docs/performance.md` (~1.5× on the pair-scoring path; 5-seed
  end-to-end −17% in the shipped benchmark).
- Platform wheels carrying the extension (Linux x86_64/aarch64, macOS
  arm64, Windows; abi3, one wheel per platform for Python 3.10+) are
  built by CI on tags and published as release artifacts. The sdist
  now includes the full `rust/` source, so anyone with a Rust
  toolchain can self-build the extension; the pure-Python wheel stays
  the canonical PyPI artifact.

## [0.16.1] — 2026-11-01

Maintenance-branch bugfix release (published from the `maint/0.16`
line; recorded here for completeness).

### Fixed
- **ingest — data loss:** the networks bridge mirrored on EVERY
  medium, so ingesting a movie that shares a TMDB id with a series
  DELETEd the series' networks rows by that id (ids collide across
  media — 69557 is both the movie *The Pumpkin Eater* and the series
  *Fauda*). The networks dim+bridge sync is now tv-only; a movie
  payload that carries networks touches neither networks table.
- **personalization — progress always False:** `get_user_title_progress`
  bound `tmdb_id` as `str()` against `$2::bigint`; asyncpg types the
  parameter INT8 and rejects the str, and the broad except swallowed
  it — so single-title progress never reported a watch. Binds the int
  directly.
- **personalization — reached_last without an episodes table:** when
  the integrator-supplied episodes table yields a NULL catalog end,
  the comparison raised internally and was swallowed, hiding episodes
  that WERE seen. An EMPTY episodes table now reports
  `watched=True, reached_last=False`; a MISSING one keeps the read's
  degrade contract (`watched=False`, never raises).

## [0.16.0] — 2026-10-30

### Changed — the per-user request path runs its reads in parallel
- `recommend_for_user` serialized ~7 DB round-trips per request; the
  seeds/watchlist/user-vector reads now run in one gather, the
  exclusion set and the seed-saga block set are prefetched alongside
  the cache read (and the recall fan-out on a miss), the tilt pass
  reuses the probed vector instead of re-probing, and explicit
  dislikes get the same 15-min cache as watched/rated sets instead of
  a DB query on every request.
- The TMDB-recs and auteur recall channels run as ONE batched query
  per channel for all seeds (per-seed rank order, caps, and via tags
  preserved exactly — verified row-identical against the per-seed
  forms on the live 25k benchmark catalog; a batch failure falls back
  to the per-seed channel). A request now takes 1 pool slot per
  batched channel instead of one per seed. The genre and KNN channels
  stay per-seed on purpose: their cost is per-seed ANN/scan CPU, which
  one serial batched query cannot beat on the documented 2-core setup
  (measured before deciding).
- New `CINE_REC_USER_SEEDS` (default 20 — unchanged behavior): how
  many top-weighted titles drive `recommend_for_user`.

### Fixed — the benchmarks were not measuring what they claimed
- `bench_e2e` seeded tv rows with ids overlapping the movies while
  only movies got genre/crew/rec bridges — a bare-id seed resolved to
  a bridge-less tv row and every channel recalled nothing, so the
  published single-seed numbers measured an empty pipeline. Tv ids no
  longer overlap; the benchmark now returns real results (n=30/60).
- `bench_personalization` seeded only the split recommendations table
  while the engine reads the unified one — the TMDB-recs channel
  benchmarked empty. The seeder populates both.

### Performance — re-measured on the documented 2-core container
- find_similar: cold single-seed ≈ 37 ms · warm 0.3 ms · 5-seed
  ≈ 81 ms (was 45/0.4/322 with the empty-recall bug).
- recommend_for_user: first request ≈ 0.5 s (includes the inline
  vector rebuild) · repeat ≈ 60–75 ms (cache hit) · other-users cold
  median ≈ 0.3 s (was 1.2 s / 0.2–0.3 s / 0.9 s — the previous numbers
  also predate the now-live user-vector ANN and discovery channels).

## [0.15.2] — 2026-10-30

### Fixed — two vector-recall channels were silently dead since 0.11.0
- The user-vector ANN recall (`generate_user_vector_candidates`) and
  the discovery row recall (`generate_discovery_candidates`) formatted
  their SQL templates with `.format(emb=...)` over strings that also
  contain `{t_*}` table-map placeholders — `str.format` raised
  `KeyError` before the query ever ran. The user-vector channel
  degraded to nothing on every install (while `vector_used: True` was
  still reported, since the flag is set before the recall executes);
  the discovery row returned `[]` via its broad except. Both now
  resolve the table placeholders first (`tables.resolve`) and then
  substitute the embedding column.
- New regression coverage: SQL-text tests through a recording pool
  (canonical + remapped table names), a live-DB assertion that both
  channels actually recall rows, and the first offline test suite for
  `_apply_user_filters` (saga advancement, seed-saga blocking,
  swap-collision dedup, degradation) — previously pinned only by
  live smoke runs.

## [0.15.1] — 2026-10-21

### Added — the MovieLens benchmark, measured and published
- The external benchmark ran end to end (catalog of 3,636 titles
  bootstrapped from the benchmark universe + MiniLM embeddings) and the
  results are published in the README and docs/benchmark.md — including
  the honest reading: on MASS-AGREEMENT ground truth popularity wins by
  construction (pairwise 0.96, coverage 0.00), TMDB's own graph ranks
  famous-but-disliked titles (0.02), and the engine (0.45) optimizes
  taste similarity, not mass agreement. Two different questions, two
  different winners — both tables published.
- `eval/build_ml_bench.py` fixes along the way: the vector codec is
  per-connection (register on the writing connection), and the tv fact
  table gets the embedding column too (eval fetches both in one UNION).

### Fixed
- docs deployment switched to publishing the built site to the gh-pages
  branch — works with the repo's existing Pages settings, no manual
  cutover needed.

## [0.15.0] — 2026-10-21

### Added — external proof, typed package, docs site
- **Public MovieLens benchmark** (`eval/build_ml_bench.py`,
  `eval/ml_judgments.jsonl`): 150 seeds / 2.25M pairs of collaborative
  ground truth derived deterministically from MovieLens ratings
  (loved-cohort agreement — independent of this engine's tuning), a
  catalog builder that runs against your own TMDB key, and two new
  eval baselines (`popularity`, `keywords`) alongside tmdb_sim and
  minilm_cosine. Full repro in the docs site's benchmark page.
- **Quantitative why**: `/v1/for-user?include_why=1` also returns
  `why_scores` (per-feature weight×value contributions), and
  `/v1/similar?why=1` attaches the same explanation. Contributions
  expose only published-weights arithmetic.
- **Typed package**: `py.typed` ships in the wheel; `mypy` passes over
  the package + ingest (CI `typecheck` job, `make typecheck`). Not
  full-strict yet.
- **Property tests** (hypothesis): score bounds, no-NaN on partial
  input, order independence, and fast-path == full-path parity on
  RANDOM pairs (complementing the fixed golden vectors).
- **Docs site** — https://cine-labs.github.io/cine-rec-engine/ :
  mkdocs-material via Pages Actions — architecture (recall → scoring →
  rerank), interactive HTTP API reference (OpenAPI), data contract,
  personalization, benchmark, stability policy. The browser demo is
  preserved under `/demo/`.

### Fixed
- `db.execute`'s `*args` annotation was `Sequence[Any]` (every scalar
  bind was a type error); several Optional-narrowing fixes mypy
  surfaced across loader/page/tmdb_recs.

- **Public MovieLens benchmark** (`eval/build_ml_bench.py`,
  `eval/ml_judgments.jsonl`, `eval/BENCHMARK.md`): 150 seeds / 2.25M
  pairs of collaborative ground truth derived deterministically from
  MovieLens ratings (loved-cohort agreement), plus two new eval
  baselines — `popularity` (vote_count) and `keywords` (Jaccard) —
  alongside tmdb_sim and minilm_cosine. Judgments carry ids/labels
  only; the catalog builder runs against your own TMDB key.
- **Quantitative why**: `/for-user?include_why=1` now also returns
  `why_scores` ({feature: weight×contribution} per title), and
  `/similar?why=1` attaches the same explanation (re-derived vs the
  first seed). `RecommendationService.explain_results()` is the shared
  path; contributions are published-weights arithmetic only.

## [0.14.0] — 2026-10-20

### Added — deployable service: versioned API, auth, image CI
- **`/v1/*` canonical routes.** The five data routes now serve
  `/v1/similar`, `/v1/page`, `/v1/by-text`, `POST /v1/feedback`,
  `/v1/for-user/{user_id}` — the same handler objects as the bare
  paths, so behavior cannot drift. The bare paths remain as deprecated
  aliases (`Deprecation: true` + `X-Deprecated-Removal: 1.0` headers,
  OpenAPI `deprecated` flag) until 1.0.
- **API-key auth**: `CINE_REC_API_KEYS` (comma-separated) gates every
  data route on both paths — `X-API-Key` or `Authorization: Bearer`,
  constant-time compare. `/health` stays open for healthchecks. For
  anything richer, `create_app(auth_dependency=...)` injects your own
  FastAPI dependency. With neither configured the API stays open
  (degrade never fail).
- **docs/stability.md**: what counts as public API (HTTP, Python, CLI,
  weights.json schema, env vars), the deprecation contract (≥2 minors
  and never before 1.0), and the support window.
- **CI `image` job**: builds the Docker image and smoke-tests it
  end-to-end against a real Postgres — seeds the demo catalog, boots the
  container with auth on, asserts 401 without a key, `/health`
  readiness, `/v1/similar` recall, and a token-signed `/v1/feedback`
  round-trip. This is the job that would have caught the
  never-failing-healthcheck bug.
- **Release wheel smoke**: the publish workflow now installs the built
  wheel into a fresh venv and asserts the package data (weights.json,
  sql/schema.sql) and the app factory before uploading — we publish
  what we test, not the editable tree.

### Breaking
- None — the bare routes keep working via aliases; `create_app` only
  grew an optional parameter.

## [0.13.1] — 2026-10-20

### Fixed — reliability pass over the serving layer
- **`/health` returns 503 when the DB is unreachable** (body unchanged:
  `{"status":"degraded"}`). A 200-degraded made every Docker
  HEALTHCHECK pass forever — the container was never marked unhealthy
  during a DB outage. `/health` is now documented as a readiness probe.
- **CORS preflight for POST works**: `CINE_REC_CORS_ORIGINS` previously
  installed `CORSMiddleware` without `allow_methods`/`allow_headers`,
  so every browser preflight for `POST /feedback` was rejected
  (400 Disallowed CORS method/headers — Starlette defaults are GET-only).
- **Prometheus labels use the route template** (`/for-user/{user_id}`),
  not the raw path — a raw-path label minted one series per user id and
  one per scanner probe, with no bound. Unmatched paths land on a single
  `unmatched` series.
- **Impression tokens are one-shot**: a replayed feedback token is now
  answered with an idempotent `{"status":"duplicate"}` instead of
  re-running side effects. `record_feedback` was already idempotent;
  `apply_skip_decay` was not.
- **Skip decay is floored** (`GREATEST(w_item * factor, floor)`,
  `CINE_REC_SKIP_DECAY_FLOOR`, default 0.05) — the "bounded nudge,
  never a bury" promise now holds even under token replay. 0 disables.
- **Swallowed DB failures are visible**: the watched/rated/dislikes
  exclusion reads log at WARNING (they used to return empty sets with a
  DEBUG-only trace, quietly re-recommending watched titles).
- **Empty cache results are hits**: the watched/rated sets and the page
  row cache treated an empty result as a miss — users with no history
  hit Postgres on every request, and empty rows were never cached.
- **Malformed env vars fail at boot, named**: `env_float`/`env_int`
  helpers raise with the variable name; `CINE_REC_SKIP_DECAY` is
  range-checked at import (a factor of 1.5 used to pass import and blow
  up inside `/feedback`). `CINE_REC_PORT` fails fast with a named error
  instead of a raw `int()` traceback (module and `cine-rec serve`).
- **TMDB API key can't reach the logs**: aiohttp exception strings embed
  the full URL (query string included) — error logging and the returned
  error surface are now stripped at `?`.
- `/for-user/{user_id}` validates `ge=1` like every other id input.
- Startup warns when `CINE_REC_IMPRESSION_SECRET` is unset (random
  per-process secret — tokens fail across workers/restarts).

### Changed
- `CINE_REC_MAX_LIMIT` env (default 100) for the `limit` ceiling.
- CI matrix and trove classifiers add Python 3.13; ruff `target-version`
  matches `requires-python` (py310); `make lint` checks the same
  directories as CI; CI carries a workflow-level `permissions: contents:
  read`; dependabot (pip + actions) and a minimal pre-commit hook added;
  SECURITY.md supported-version refreshed.

## [0.13.0] — 2026-10-11

### Added — blend tuning: fit the embedding mix from the same judgments
- **`eval/tune_weights.py --tune-blend`**: also fits the per-column
  embedding blend (today a fixed `COSINE_BLEND` config). Columns are
  discovered on the fact tables (vector-typed `embedding_*`, through
  the table remap — the registry alone can't see unregistered columns);
  the fit expands the cosine feature into one feature per column, which
  keeps scorer and blend in ONE linear logistic pass; the report
  evaluates the DEPLOYED model exactly (renormalized average over the
  seed-held columns, text-overlap fallback, matching scoring.py) against
  the heuristic + current-blend baseline.
- Artifacts may carry a `cosine_blend` section — `CINE_REC_WEIGHTS`
  applies it at load time (live-module-attribute pattern; positive
  weights only). The tuner also prints the zero-code-change
  `CINE_REC_COSINE_BLEND=...` equivalent.
- Live-verified on a synthetic second embedding column: discovery,
  fitting, artifact emission, engine-side load, eval run, graceful
  single-column skip.

## [0.12.0] — 2026-10-11

### Added — public weight tuning: fit your own judgments
- **`eval/tune_weights.py`**: self-service fitting of the 22-feature
  scorer to a user's OWN preference judgments (public jsonl format:
  seed + good/bad lists). Deterministic pure-Python pairwise logistic
  descent, L2 anchored to the heuristic prior (distance-from-init, so
  small judgment sets cannot drag the scorer away without evidence),
  whole-seed holdout split with the heuristic baseline shown next to
  the fitted accuracy, min-pairs guard, and a loud warning if the fit
  tests worse than the heuristic. Emits the weights.json schema.
- **`CINE_REC_WEIGHTS=/path/artifact.json`**: load an owner-fitted
  artifact instead of the bundled weights (same partial-blending
  semantics; a broken path fails LOUDLY to heuristic). `cine-rec check`
  now reports the active scorer (heuristic / learned bundled /
  learned @ custom path).
- **`eval/eval.py --judgments <path>`**: gate on your own judgments file
  end-to-end (tune → eval → serve).
- README "Fit your own" section; AGENTS.md privacy rule clarified: a
  generic bring-your-own-data tuner is public tooling — the ban covers
  artifacts of OUR tuning runs, not the generic tool.

## [0.11.1] — 2026-10-09

### Fixed — model-registry back-compat
- **Legacy model keys resolve again**: registered spaces resolve by
  name (case-insensitive), and `original` is a first-class entry (the
  base `embedding` column, the same key `CINE_REC_EMBEDDING=original`
  names). A deployment that stored model choices under pre-package
  names no longer silently degrades those users to the default after
  upgrading.
- **`v4` solo cosine weight corrected 10.0 → 26.0** — the strong-space
  default every other embedding column already carries; 10.0 was the
  lightweight-space price and weakened solo `v4` requests.

## [0.11.0] — 2026-10-08

### Added — bring-your-own tables & one-command deploy
- **Table-name remapping** (`cine_rec_engine/tables.py`): every table
  and view the engine or the ingest loader touches (41 logical names)
  can be pointed at your own names via a JSON map
  (`CINE_REC_SCHEMA_MAP`) or per-table env overrides
  (`CINE_REC_TABLE_TMDB_MEDIA=app_media`). Names map; columns remain
  the documented contract (thin alias views cover column differences —
  the §6 compatibility views are the reference pattern). The ingest
  loader writes through the same registry, so engine and ingest can
  never disagree. Unknown keys and invalid names are rejected at load;
  an explicitly mapped table missing from the database **fails startup
  loudly** (via `init_db.check_schema`) so a misconfigured map never
  looks like empty results — missing default names keep the
  degrade-never-fail behavior.
- **`cine-rec` console command** (`[project.scripts]`):
  `cine-rec init` (idempotent schema apply — catalog + user layer,
  bundled as package data under `cine_rec_engine/sql/`, sync-guarded
  against `docs/` by a test), `cine-rec check` (connectivity, schema,
  map verification, degraded-channel report), `cine-rec serve`
  (uvicorn boot honoring `CINE_REC_HOST/PORT`).
- **Deployment knobs in the serving lifespan**: `CINE_REC_POOL_SIZE`
  (default 20 — small pools dominate cold latency), `CINE_REC_AUTO_INIT=1`
  applies the schema on boot before accepting traffic (the user layer
  degrades with a loud warning when the pgvector extension is absent).
- **Docker/compose**: the image honors `CINE_REC_PORT` in both CMD and
  healthcheck; `deploy/docker-compose.yml` is the commented self-host
  starter (env knobs, optional map-file mount, impression secret).
- README gained a full **Configuration** section (every env var) and a
  **Bring your own tables** guide.

### Changed
- All engine SQL is built through `cine_rec_engine/db.py` helpers that
  resolve `{t_<name>}` placeholders — behavior and results are
  identical with no map active (regression-gated by the eval suite;
  scoring paths untouched).

## [0.10.0] — 2026-10-08

### Added — M3 (RFC §5): regression hardening
- **160-pair consensus judgments file** (was 10 hand pairs): stratified
  by genre × decade × medium, generated by `eval/build_judgments.py`
  from the bundled demo catalog. Inclusion = two-agreement consensus (a
  structured-metadata rule AND the embedding space must agree; goods
  are TMDB-graph-head or genre+keyword-overlap picks that are
  story-disjoint from the seed — the engine collapses collections and
  blocks the seed's own saga by design, so saga siblings are never a
  valid expectation). `--validate` scores the file per rule against a
  live DB before any gate is wired.
- **Raised eval gates, enforced in the harness itself**: `eval/eval.py
  --min-pairwise 0.75 --min-ndcg 0.28 --min-coverage 0.50` exits
  nonzero on failure; CI calls it directly (no output parsing). Engine
  measures 0.88 / 0.34 / 0.58 on the new file. The RFC's 0.40 NDCG
  target was pre-measurement — even a pure-cosine oracle cannot clear
  it on the 830-title pool; floor set measured-minus-margin (noted in
  the RFC). The coverage floor is the list-diversity non-drop guard.
- **Local integration harness**: `pytest -m integration` /
  `make test-integration` runs the CI demo-eval class of tests — recall
  smoke, the eval regression gate, personalization end-to-end (watched/
  disliked never resurface, vector channel active, second request is a
  cache hit), and the user-tilt contract — against a throwaway
  pgvector container (auto-spun) or `CINE_REC_INTEGRATION_DSN`. Skips
  cleanly offline; the offline suite stays the default loop.
- **`GET /metrics`** (Prometheus text): per-path latency histogram,
  cache hit rate, recall-channel coverage — plain in-process counters
  (`cine_rec_engine/metrics.py`), observed from the serve middleware,
  the cache get/set paths, and the channel-harvest loop.
- **The six reserved cinematic features are documented** (narrative/
  tone/arc/pacing/audience + heuristic_score): not covered by the
  published weights.json by design — tagger inputs are private
  enrichment; narrative/pacing/arc are always 0 in public builds.
  Noted in `FEATURE_NAMES` and a `_schema_note.reserved_features` block
  in weights.json. Kept, not pruned (golden parity).

### Fixed — M3
- **The genre-gate pre-filter silently ate the TMDB graph head**:
  `optimize_candidate_selection` applied the local vote floor BEFORE
  the `via` bypass, so behavioral recommendations under the vote floor
  (often the graph's rank 1-2 "people also liked") were recalled and
  then dropped — engine pairwise on the consensus file jumped 0.72 →
  0.88 once the bypass covers the vote floor too (rating floor stays).
- **`build_user_vector` read a stale embedding-column copy**: the
  module-level from-import meant runtime embedding-space switches
  (tests, smoke scripts, per-model spaces) built user vectors from the
  default column — silently None when that column doesn't exist. Now a
  call-time config read, like queries.py.

### Added — M2 (RFC): exploration budget, feedback loop, NL cold start
- **Exploration budget** (RFC §2) — a deterministic discovery slice on
  every personalized list: `EXPLORE_SHARE` (default 0.12, env
  `CINE_REC_EXPLORE_SHARE`, per-request `explore=` on /similar,
  /for-user, /page; capped 0.5, 0 disables). Eligible picks are NOVEL
  (genre-disjoint from the user's top-3 clusters) AND RELEVANT
  (user-vector affinity ≥ the main list's median) — no RNG anywhere;
  top-3 pinned; picks re-inserted at fixed downstream slots. Without a
  relevance signal it degrades to the plain list — exploration without
  relevance is noise. `/page` also gains a `discover` row: titles
  nearest the user vector OUTSIDE her top clusters (SQL-level genre
  exclusion, ANN-ranked).
- **Outcome feedback loop** (RFC §4) — `POST /feedback {token, outcome,
  tmdb_id}` over the M1 impression tokens (now carrying composite
  id+media_type keys): `click`/`dislike` → `record_feedback` (new
  `click`/`skip` kinds, schema constraint updated), `watch` →
  `record_event` (transactional w_i), `skip` → bounded decay
  `w_item × SKIP_DECAY` (default 0.9, env) — a nudge, never a bury.
  Tokens are HMAC-verified and scoped: only served titles are
  feedable. No trainer, no queue — outcomes flow through the existing
  §D/§J machinery.
- **Natural-language cold start** (RFC §3B) — `GET /by-text?q=…`: a
  virtual seed built from the query text rides the existing
  `seed_info_override` seam. With `CINE_REC_ENCODER="module:function"`
  (bring-your-own encoder), the query embeds and anchors KNN recall +
  the cosine feature (`seed_vectors`); without one, an honest
  popularity-floor fallback ranked by text overlap. No history needed.
- **Shared page context** (M1 latency follow-up) — compose_page fetches
  the user's exclusions + vector ONCE and threads them through every
  row (`find_similar(user_context=…)`): warm /page 160ms → ~75ms on the
  demo stack.
- **Eval beyond-accuracy columns** — coverage@10 and novelty@10 in
  `eval/eval.py` output (pairwise stays column 3, so the CI gate parse
  is unchanged). Baselines on the 10-judgment pool: engine 0.82/0.46 —
  no accuracy regression.
- **Fixed** (found live): the batched semantic-similarity SQL built
  `SELECT id, id, …` unions (`_fact_emb_union` callers prefixed `id,`),
  failing with AmbiguousColumnError on every find_similar and silently
  killing the cosine feature; also `seed_info_override` requests never
  initialized `batch_results` (UnboundLocalError); and a merge indent
  error made `_tilt_scores` return after its first row.

### Added — M1 (RFC): page delivery, session filters, impression tokens
- **`GET /page`** — a page of themed rows in one call
  (`top_picks,because:<id>[:mt],hidden_gems,trending:<genre_id>`): rows
  execute concurrently through the existing pipelines (a `because:` row
  lands in the same find_similar cache entry a direct call would),
  cross-row dedup is first-row-wins, a failing row degrades to an
  omitted row — never a failed page. `hidden_gems` = high-rated
  under-seen titles (rating ≥ 7.0, votes 30–2000 intersected with the
  per-medium floor, ranked rating DESC / votes ASC, movie/tv
  interleaved, scoped to the user's top genre clusters when known).
  `trending:<genre>` = popularity slice above the vote floor.
- **Session/context filters** on `/similar` and `/page`:
  `year_min`/`year_max`, `genres`/`exclude_genres` (genre ids),
  `max_runtime` (minutes; movies only — tv has no runtime column).
  Validated (`queries.normalize_filters` — loud 400s on contradictions
  like a genre both pinned and excluded), applied at the recall
  boundary BEFORE scoring and the limit cut, and hashed into the
  find_similar cache key (`fl=` fingerprint) — a hit can never serve a
  list computed under different constraints.
- **Impression tokens** (`cine_rec_engine/impressions.py`) — every
  served page row carries a stateless HMAC-SHA256 token recording what
  was shown to whom (user, row kind, served ids, exp). Secret:
  `CINE_REC_IMPRESSION_SECRET` (random per-process when unset). M2's
  `/feedback` verifies with the same function.

### Added
- **Controlled item-to-item tilt** — `find_similar(seed, user_id=…)` now
  personalizes the ORDERING, never the pool: after watched/dislike
  filtering and saga advancement, candidates get a boost-only,
  multiplicative affinity term (`score·(1+USER_TILT_ALPHA·max(cos,0))`,
  default α=0.15, env `CINE_REC_USER_TILT_ALPHA`) toward the user's
  vector — ensured on demand in the request's model space. The seed's
  relevance stays primary (a 2× better candidate can never be overtaken;
  negative affinity never buries). Applied post-cache on both the fresh
  and cache-hit paths; results carry `user_affinity` when tilted. The
  shared cache payload remains user-agnostic.
- **RFC for the next evolution** — `docs/rfc-next-evolution.md`: page-of-
  rows delivery (`/page`), deterministic exploration budget, session
  shaping (filter params + natural-language cold start via the virtual-
  seed seam), impression tokens & outcome feedback through the existing
  §D weights (no trainer), and regression hardening. Phased M1–M3.
- **Standalone HTTP serving** — `cine_rec_engine/serve.py`, installed
  via the new `serve` extra: FastAPI `/similar` (bare or `id:media_type`
  seeds, optional `user_id` filtering, `model` space selection),
  `/for-user/{id}` (the personalized row, `include_why`, `model`), and
  `/health` (DB readiness). `Dockerfile` + `.dockerignore` ship a
  single-container service; `CINE_REC_CORS_ORIGINS` opts into CORS;
  every response carries `X-Process-Time-Ms`. Unknown model names are
  400s, mixed seed forms are rejected (movie/tv id collision guard).
- **Per-model user vectors, fully on demand** — `recommend_for_user(vector_space=…)`
  now runs one `REC_MODELS` space end to end: `ensure_user_vector`
  resolves the space's own embedding column, the ANN recall searches
  that column (`emb_column=`), and `find_similar(rec_model=…)` scores
  cosine in the same space. The architecture no longer depends on any
  nightly batch — `nightly_recompute` is optional fleet tooling.
- **Plug-and-play user vectors**: `recommend_for_user` now rebuilds a
  missing or stale user vector inline (`user_vector.ensure_user_vector`)
  before the ANN channel runs — the personalized row works from the
  first request, no nightly cron required. One freshness probe per
  request, at most one rebuild per `USER_VECTOR_MAX_AGE_HOURS` window
  (default 24h, env `CINE_REC_USER_VECTOR_MAX_AGE_HOURS`) per user.
  A registered-model space (`model_spaces.REC_MODELS`, e.g. `minilm`)
  rebuilds from its own embedding column. Every failure mode degrades
  to "no vector" — never an error on the request path.

### Fixed
- **Stored user vectors failed to load (`TypeError: 'Vector' object is
  not iterable`)**: pgvector's asyncpg codec returns `pgvector.Vector`,
  which `list()` cannot iterate. `ensure_user_vector` swallowed the
  error — from a user's SECOND request on, the ANN channel silently
  died AND the `xc=` cache-key component flipped, forcing a full
  pipeline recompute (~1.2 s) instead of a cache hit. Both load paths
  now coerce via `.to_list()`; regression-pinned with real
  `pgvector.Vector` values. `recommend_for_user` warm requests:
  ~1.2 s → ~0.2 s.
- **The KNN recall channels were dead on every schema built from this
  repo (bundled demo included)**: both channels selected the embedding
  column from the `tmdb_media` compatibility view, whose column list is
  fixed at CREATE time — later `ALTER TABLE ... ADD COLUMN` on the fact
  tables never appears in it, so the first KNN query raised
  `UndefinedColumnError` and latched both channels off for the process.
  The channels now query the fact tables directly (per-medium arms,
  ANN-index-served, cross-media merged in SQL).
- **The user-vector ANN query forced a full sort of both fact tables**:
  its `ORDER BY` over the unioned result couldn't use the ANN indexes.
  Each branch now keeps its own `ORDER BY ... LIMIT` (hnsw/ivfflat
  index scan, verified by EXPLAIN) and only the ≤2×limit survivors are
  merged — the query measured ~6× faster at 25k titles.
- **The ANN channel now runs lazily inside `find_similar`** (new
  `extra_factory`/`extra_limit` params): a cache hit skips the ANN
  query entirely (its rows only feed the compute path) while the cache
  key stays stable across requests. The uvec channel's degrade latch
  now disables the key its guard checks instead of one nothing reads.
- **The cosine feature was silently dead alongside the KNN channels**:
  `semantic_overview_similarity` also read embeddings through the
  `tmdb_media` view (empty result on any schema upgraded in place, so
  the plot-similarity feature fell back to nothing for every candidate
  not recalled by KNN). It now reads the fact tables, and multi-seed
  requests use a new `semantic_overview_similarity_batch` — ONE
  cross-join query per blend column instead of one query per seed
  (15–20 queries → 1; ~40 ms total at 25k titles).
- **The two KNN channels issued duplicate queries per seed**: they share
  the same embedding column in every configuration and differ only in
  vote floor, so `find_similar` now runs ONE per seed at the looser
  floor (`generate_knn_candidates(vote_floor=…)`) — the strict-floor
  result was a near-subset of the loose one. ~18 fewer queries per
  personalized request; `ENABLE_KNN_FINETUNED=false` restores the
  strict single-channel form.
- **The per-user filter pass planned catalog-wide scans**: both saga
  queries (seed-saga blocking, watched-saga advancement) now go straight
  at `tmdb_movies` with a new partial index `tmdb_movies_collection_idx`
  (added to `docs/schema.sql`; existing deployments should CREATE INDEX
  CONCURRENTLY the same statement) — the members query measured 67 ms
  through the view, ~15 ms and index-served now.
- **`recommend_for_user` could surface watched/disliked titles outside
  the seed set**: it passed `user_id` to `find_similar` without an
  `exclude` context, and the per-user pass (watched/dislike filtering +
  saga advancement) only runs when `exclude is not None`. It now always
  passes an empty exclude set to arm that pass. Regression-pinned by an
  offline test on the call contract.

## [0.6.0] — 2026-09-28

### Fixed — the public contract (external review round)
- **Composite keys everywhere** (review finding: "TMDB id is not unique
  across media"): `recommend_for_user` now passes `(id, media_type)`
  tuples instead of bare ids; every bridge subquery in the hot
  seed/candidate queries (`genres`, `keywords`, `companies`, `networks`)
  is keyed `(media_id, media_type)` — previously a movie/tv id collision
  could blend genres across media.
- **Cache key completeness**: `limit`, `randomness`, `seed_weights`,
  embedding column, and extra-candidate count are now part of the
  `find_similar` cache key (+ a `v=` format version) — a hit can no
  longer serve a stale list computed under different parameters.
- **Docs match code**: "up to 1000 seeds" → the real `MAX_SEEDS=20`;
  `seed_weights` documented as influence (higher = more), with the
  classic inversion mistake called out.
- README/SECURITY/classifiers aligned to the current version (0.5.x
  support; Python 3.10–3.12 like CI); one catalog number everywhere
  (830).

### Eval honesty
- The "cosine" baseline was character-bigram Jaccard mislabeled. It is
  now **real MiniLM‑384 cosine** on the same vectors the demo ships.
  Result: cosine wins pairwise (0.89 vs 0.82), the engine wins ranking
  (NDCG@10 0.46 vs 0.05) — README states both, with the tradeoff.
- The judgments set is explicitly labeled smoke-scale (10 judgments), a
  regression gate — not a power claim.

### CI
- New `demo-eval` job: real Postgres+pgvector service, seeds the bundled
  catalog, end-to-end engine smoke, then the eval harness as a
  regression gate (pairwise ≥ 0.70). Catches the SQL/enrichment bug
  class (0.5.1 zeroed features, 0.5.3 recall) the offline suite can't.
- `ruff` now covers ingest/, eval/, demo/, benchmarks/ in CI (matches
  the Makefile).

## [0.5.3] — 2026-09-28

### Fixed
- **#1** — cross-media genre recall: a single global `ORDER BY popularity`
  UNION let fresh high-popularity titles bury genre-matching classics
  (Se7en under a Pulp Fiction seed). The channel now orders by
  genre-overlap count, then a vote×rating quality blend, then popularity,
  and keeps a **per-medium budget** — one hot medium can no longer starve
  the other's candidates. Verified: all originally-failing recall pairs
  return; the only remaining "miss" is same-collection saga dedup
  (one slot per story — by design).
- **#2** — persona recommendations in the demo showed WHY labels with
  weight 0.0; they now run the same weighted feature pass as the tab
  seeds (against the persona's top-w_i seed).

## [0.5.2] — 2026-09-28

### Demo v2 — production-grade recommendations in the browser
The demo gap vs the production deployment was data, not engine: the old 400-title
pool had no embeddings (bigram-cosine fallback) and its TMDB rec edges
pointed outside the pool (the strongest feature, dead). v2 ships:
- a RECOMMENDATION-CLOSED catalog (830 titles, 16,600 in-pool rec edges —
  every title's "people also watched" is inside the pool)
- bundled MiniLM (384d, public encoder) embeddings for all 830 titles →
  real semantic cosine + the KNN recall channel live, no API/model needed
- demo output now matches production character: TDK → Batman Begins / Memento /
  Insomnia with "same saga · same director · shared cast"
- eval runs in the same same-medium recall mode as production (the
  cross-media genre branch popularity-cuts classics — an eval artifact
  that understated the engine); numbers: 0.82 / 0.46 vs cosine 0.69/0.02

## [0.5.1] — 2026-09-28

### Fixed — enriched features were silently zero in ranking
`_entity_profile` (the v0.2.0 hot-path optimization) read keywords,
cast, companies, networks, style and crew ids from the recall row
instead of the enriched data — every enriched feature scored 0 for
every candidate, collapsing ranking onto genre+cosine+rating (and
letting the low-votes flag decide ties; that's how a thin new title
could outrank The Sopranos under a Breaking Bad seed). The parity
tests passed because they exercise the public API, where cand and
cand_data are the same dict. Fixed by mirroring feature_vector's field
ownership exactly; demo re-ranked (Sopranos #1, Better Call Saul via
"same network"), eval NDCG@10 0.36 → 0.49, pairwise unchanged at 0.83.

## [0.5.0] — 2026-09-28

### The closed user path (spec v0.3 §A–§D)
- `recommend_for_user(user_id)` now returns the full story — no pipeline
  assembly by the caller: `results`, `reason`
  (personalized/watchlist/**cold_start** — cold start is an EMPTY list by
  design, never silent blockbusters), top-10 seeds with w_i,
  `vector_used`, and per-result **why** (`include_why=True`).
- Cold-start product rule: < 3 weighted titles ⇒ watchlist blending, not
  a persona claim (`recommendation_plan`, pure + unit-tested).
- Debug log per request: top seeds with weights, exclusions, vector
  channel — a bad list is now explainable from the log.
- `explain_features` — the why as a reusable, tested API (distinctive
  features only; near-constant ones never explain a choice).
- `examples/for_user.py` — the copy-paste user path over the demo
  catalog; asserts watched titles never leak. Verified live: two demo
  personas produce entirely different lists (Nolan-fan → The Prestige
  "same director"; crime-TV → Sopranos/Dexter), each row with why.
- **Letterboxd CSV import** (the one external source, §D):
  `cine_rec_engine/letterboxd.py` + `examples/import_letterboxd.py`.
  Rating ≥3.5 → favorite seed, ≤2 → dislike (hard-filter), misses are
  reported, never fuzzy-guessed. BOM-tolerant parser unit-tested.
- `docs/personalization.md`: the event-contract table (required fields,
  degradation rules — missing duration, no episodes, no embeddings),
  the saga rule spelled out, nightly cron, Letterboxd flow.

### Fixed (caught by the new tests)
- `explain` fallback could reintroduce near-constant features; empty why
  is now honest "nothing distinctive".
- Letterboxd BOM handling was double-escaped.

## [0.4.0] — 2026-09-27

### Added — 60-second demo, evaluation, packaging

- Published to PyPI: `pip install cine-rec-engine`.
- `demo/` — one-command demo with NO TMDB key: `docker compose up` starts
  Postgres + pgvector, seeds 400 real top-rated titles (bundled 5MB dump,
  fetched by this repo's own ingest), and prints recommendations with the
  WHY (top contributing features per result). Verified from a clean
  machine.
- `docs/demo.gif` — the demo, as a terminal recording.
- `eval/` — offline harness (pairwise accuracy + NDCG@10) with three
  methods on hand-curated judgments; engine 0.83/0.36 vs cosine 0.63/0.04
  and the TMDB graph 0.09/0.13 on the demo pool.
- README: demo up top, measured-baselines table, PyPI install path,
  friendlier framing of what ships and what doesn't.

## [0.3.0] — 2026-09-27

### Added — personalization end-to-end (spec v0.2 §B–§J)
- `docs/user_data.sql` — the user layer: raw `user_watch_events`,
  `user_feedback`, derived `user_title_stats` / `user_stats` /
  `user_genre_stats` / `user_vectors` (multi-persona storage), and the
  legacy `user_watches` contract as a DERIVED view (schema.sql §7
  slimmed accordingly).
- `cine_rec_engine/user_weights.py` — the §D formulas: movie completion
  scoring with pause penalty, series depth ladder (3-episode rule,
  floors, last-episode exits), drop-off filters, 30-day recency
  half-life, rewatch/favorite/watchlist/dislike engagement, clip at 1.5.
  28 offline tests pin every branch.
- `cine_rec_engine/user_stats.py` — `record_event` (single transaction:
  event + title stats + w_i + last_event_at, §J), `record_feedback`,
  `refresh_user_stats` (full §C profile + genre distribution),
  `recompute_weights`, `nightly_recompute` (§G.2).
- `cine_rec_engine/user_vector.py` — weighted aggregation + L2 (§E.1),
  no fake zero vectors, storage with `vector_updated_at`/`persona_count`.
- Engine §F: `recommend_for_user()` — top-w_i seeds + a user-vector ANN
  recall channel merged through the existing LTR scorer; explicit
  dislikes hard-filtered alongside watched/rated.
- `benchmarks/smoke_personalization.py` — the live end-to-end smoke
  (events → weights → stats → vector → filtered recommendations),
  verified against PostgreSQL 16 + pgvector.

### Fixed (found by the live smoke)
- pgvector extension is named `vector`, not `pgvector`.
- Aggregation SQL: column ambiguity, LATERAL last-event join, FILTER
  clauses require WHERE, aggregates are illegal inside FILTER.
- rewatch semantics: a re-view of the SAME unit — episodes after the
  first are progress, not rewatch (series scores were inflated ~1.5×).
- `dropped` stays §D.1-pure (a disliked-but-completed movie is completed,
  not dropped).
- pgvector codec registration on every connection that reads vectors.

## [0.2.1] — 2026-09-27

### Fixed (ingest — review findings)
- TV `append_to_response` lost the separator before `external_ids`
  (`…recommendationsexternal_ids,`) — tv `imdb_id` was never fetched. The
  list is now built programmatically (separator bug structurally impossible).
- Bridges MIRROR the payload instead of accumulating: rows removed from
  TMDB (recast actors, dropped keywords/networks/companies) are deleted;
  cast/crew changes upsert (character name, department). Behavioral recs
  prune ranks beyond the fresh page.
- `refresh` is the full daily loop: export diff for ids that crossed the
  popularity threshold after debut (Changes never lists them) → then
  `/changes` pages through the SAME adult + popularity gate as bootstrap.
- `bootstrap` skips ids already in the DB (resumable; `--force` to
  refetch) and ingests concurrently (default 8 queue workers) under the
  token-bucket rate limiter — the serial per-id await made bulk loads
  crawl regardless of the rate budget.

## [0.2.0] — 2026-09-27

### Performance (measured on the 25k-title synthetic bench, PostgreSQL 16)

| scenario | before | after |
|---|---|---|
| cold single-seed `find_similar` (median) | 2,426 ms | **45 ms** (54×) |
| 5-seed `find_similar` | 2,058 ms | **322 ms** (6.4×) |
| warm (cache hit) | 0.4 ms | 0.4 ms |
| scoring loop | 98.2 µs/pair | **26.7 µs/pair** (3.7×) |

- **Scoring loop**: per-entity profiles built once instead of per (candidate,
  seed) pair; lazy imports hoisted; single accumulation pass. Outputs
  within 1 float ULP of the original (golden-vector tests; set-iteration
  order makes float sums hash-seed dependent, so exact bits are not
  portable — sums are now deterministic via sorted iteration).
- **MMR**: incremental max-similarity — n·k pair computations instead of
  k²·n/2, pick order provably identical (30/30 random-trial parity).
- **TMDB sync latency bomb**: 4xx (≠429) responses are non-retryable — an
  absent/invalid API key used to burn ~2s of retry sleeps per cold seed;
  no-key now skips HTTP entirely.
- **KNN channels** latch off after the first missing-column/extension error
  instead of re-running the failing SQL per seed.
- Benchmarks shipped: `benchmarks/bench_scoring.py` (pure-Python hot loop,
  no DB) and `benchmarks/bench_e2e.py` (seeds + drops a synthetic 25k-title
  catalog in any Postgres).

## [0.1.3] — 2026-09-27

### Fixed
- `find_similar(user_id=...)` — the documented per-user filtering is now a
  real parameter: loads the user's watched ∪ rated pairs from
  `user_watches`/`title_ratings` and merges them into `exclude`
  (degrades to the explicit `exclude` on lookup failure). Previously
  `user_id` was documented in the README but absent from the signature.
- Learned weights now apply **partially**: `CINE_REC_SCORER=learned`
  blends the artifact's features over the heuristic baseline instead of
  rejecting the shipped 22/28-feature `weights.json` outright — the
  published artifact is usable, missing features keep heuristic values.
- `pgvector` import guarded inside the KNN recall path — the channel now
  degrades to empty when the optional package is absent instead of
  raising ImportError.
- Redis cache: probed once per process (no ping per call); a dead Redis
  falls through to the in-process TTL cache.
- Export download streams gzip lines instead of buffering the full file
  (the movie export decompresses to hundreds of MB).
- Ingest pacing: real token-bucket rate limiter (≤ req/s), not a
  concurrency semaphore; people rows upsert in one statement.

### Fixed (docs)
- Stale `engine/...` paths in README/models/schema comments → the real
  `cine_rec_engine/` package layout; pgvector import in the cosine
  channel guarded like the KNN channel.

### Changed
- `--genres-first` → `--skip-genres` (the old flag was always-true).
- cron example no longer relies on shell `$VARS` cron never expands.

## [0.1.2] — 2026-09-27

### Fixed
- `feature_vector` produced a 27-entry vector against 28 feature names:
  `narrative_match` was computed but never emitted, so from index 22 every
  mood feature was multiplied by its neighbor's weight (`tone_compat` at
  narrative's 1.5 instead of its own 5.0, etc.). The vector now carries
  all 28 features; weight/feature alignment is pinned by tests.
  Synced from the upstream production deployment of this engine.

## [0.1.1] — 2026-09-27

### Added
- Canonical split mirror schema: movies and TV as two fact tables with
  independent TMDB id spaces, shared dimensions, per-medium genre lists
  and bridges, per-medium behavioral recommendation tables — plus
  compatibility views that serve the engine unchanged (reads through
  views; the engine's upsert target stays a physical table).
- Built-in ingest (`ingest/`): daily-export discovery with adult +
  popularity filters, one-call-per-title loading via
  `append_to_response`, cast top-5 / crew job whitelist, genre-list sync,
  ≤40 req/s with Retry-After backoff, upsert-by-PK writes, the acceptance
  rule, and a `refresh` pass over `/movie/changes` + `/tv/changes`.
- 14 offline tests for the ingest logic (54 total).

## [0.1.0] — 2026-09-27

First public release: the similar-titles engine, extracted as-is from a
production system that serves it daily.

### Added
- `RecommendationService.find_similar()` — single-seed and multi-seed
  (up to 1,000) similar-title retrieval with per-seed weights,
  movie/series auto-balancing, MMR diversification, and noise control.
- SQL recall channels: genre+popularity, keywords, cast, crew (auteur with
  decay), companies, networks, collections, cached TMDB behavioral
  recommendations, pgvector KNN (optional).
- 22-feature learned scorer; fitted weights published in
  `cine_rec_engine/weights.json` (pairwise logistic regression, thousands
  of curated pairs).
- Per-user filtering: watched/rated exclusions and saga advancement over
  the schema's `user_watches` / `title_ratings` tables (swap in your own
  event tables by editing one SQL constant).
- Graceful degradation for every optional input: embeddings, Redis,
  behavioral cache, cinematic tags — missing pieces disable features,
  never queries.
- In-process TTL cache fallback when Redis is absent.
- `docs/schema.sql` (full expected schema), `docs/data.md` (building a
  daily-refreshed local TMDB mirror), offline test suite (40 tests).
