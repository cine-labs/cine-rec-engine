# cine-rec-layer-same-language

The smallest layer for [cine-rec-engine](https://github.com/cine-labs/cine-rec-engine)
that changes a score: one feature — two titles were made in the same
language — read straight off the titles. Nothing to store, nothing to
build. The engine loads it by name and nothing else.

| Path | What it is |
|---|---|
| `same_language/layer.py` | the layer: `LAYER`, on `LayerBase`, with one FeatureProvider |
| `tests/test_contract.py` | the engine's contract with the layer |
| `pyproject.toml` | the package, and the entry point the engine finds it by |

## Develop

    pip install -e ".[dev]"
    pytest

`pytest` runs the engine's contract kit on synthetic titles, with no
database.

## Run it

    export CINE_REC_LAYERS=same_language
    cine-rec layers check                 # what a server would load, and why not
    cine-rec layers explain 27205 155     # the feature on one pair, feature by feature

A server started with `CINE_REC_LAYERS=same_language` loads the layer
with everything else. The feature's full name is `same_language.<feature>`
— `same_language.same_language` here — under its layer, as every layer's
features are.

## Give the feature a weight

It starts at 0 and changes no order. One way is the layers config file
(`CINE_REC_LAYERS_CONFIG`):

```json
{"same_language": {"weights": {"same_language": 1.5}}}
```

Another is fitting it on your own preference judgments, which writes a
weights file the server reads:

    CINE_REC_LAYERS=same_language python eval/tune_weights.py \
        --dsn ... --judgments mine.jsonl --out my-weights.json
    CINE_REC_SCORER=learned CINE_REC_WEIGHTS=/abs/my-weights.json cine-rec serve

Then look at what it does — `cine-rec layers explain 27205 155` shows the
value, the weight and what it adds — before trusting it.

## Then

- Copy this folder and change the feature: that is a layer of your own.
- Add what the layer needs, one hook at a time: `enrichers()` to fetch
  data for the seeds and the candidates, `channels()` to recall
  candidates the engine does not find, `rerankers()`, `spaces()`,
  `migrations()` with `tables()` for storage of its own, `jobs()` to
  build it. Each has its checks in the contract kit. For a project with
  all of it in place, start from `cine-rec layers new <name>`.
- Raise `version` when what the feature means changes: the version
  enters the cache key, so nothing stale is served.
