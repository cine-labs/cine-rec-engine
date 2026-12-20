"""What `cine-rec layers new <name>` writes: a layer project that loads,
meets the contract kit, and has every part in place — one feature for
real, the others a hook away in a comment. Nothing here is installed or
run by the command; the files are only written.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Dict

from .. import __version__
from .api import LAYER_NAME, LayerError

__all__ = ["FILES", "scaffold"]

_PYPROJECT = string.Template('''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "cine-rec-layer-$layer"
version = "0.1.0"
description = "A layer for cine-rec-engine"
requires-python = ">=3.10"
dependencies = ["cine-rec-engine>=$engine_version"]

[project.optional-dependencies]
dev = ["pytest", "pytest-asyncio"]

[project.entry-points."cine_rec_engine.layers"]
$layer = "$layer.layer:LAYER"

[tool.setuptools.packages.find]
include = ["$layer*"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
testpaths = ["tests"]
''')

_PACKAGE = string.Template('''"""$layer — a layer for cine-rec-engine, enabled by its name."""
''')

_LAYER = string.Template('''"""$layer — a layer for cine-rec-engine.

A layer adds features, recall candidates, enrichment, reranking or
embedding spaces to the engine without touching its core. The engine
calls the hooks below; each one is optional, and `tests/test_contract.py`
holds this layer to what the engine asks of it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from cine_rec_engine.layers import FeatureSpec, LayerBase, Migration

HERE = Path(__file__).resolve().parent
MIGRATIONS = HERE / "migrations"


class SameOriginalLanguage:
    """A FeatureProvider: one number per pair, read from the titles themselves.

    `compute_batch` gets the whole matrix at once — every seed, every
    candidate — and returns, per seed, per candidate, one number per
    spec. Here one: 1.0 when both titles were made in the same language.
    What a provider may read is on the `Entity`: `key`, `info` (the
    core's fields), and `ext` (what Enrichers wrote).
    """

    specs = (FeatureSpec("same_language", "same original language", 0.0),)
    requires = frozenset()       # the ext keys it reads: none here
    needs_core_vector = False    # True to be handed the 28 core values per pair too
    offload = False              # True to run in a worker thread, under the budget

    def compute_batch(self, seeds: Sequence, cands: Sequence, pair=None):
        return [[[self._same(seed, cand)] for cand in cands] for seed in seeds]

    @staticmethod
    def _same(seed, cand) -> float:
        language = seed.info.get("original_language")
        return 1.0 if language and language == cand.info.get("original_language") else 0.0


class LAYER(LayerBase):
    """The layer as the engine loads it. `name` is lower-case letters and
    underscores; `version` enters the cache key — raise it when the
    layer's data or its features change."""

    name = "$layer"
    version = "0.1.0"

    def features(self):
        """What the layer adds to a score. A feature at weight 0 changes
        no order: give it one in the layers config file, or fit it with
        the public tuner on your own judgments."""
        return (SameOriginalLanguage(),)

    def migrations(self):
        """The layer's tables, as SQL run in the order of the ids by
        `cine-rec layers migrate`. A migration that ran never changes:
        add the next one instead."""
        return [Migration("0001_init", (MIGRATIONS / "0001_init.sql").read_text("utf-8"))]

    def tables(self):
        """The tables the engine should know about: each is reachable in
        the layer's SQL as {t_${layer}__<table>}, wherever the schema map
        puts it."""
        return ("notes",)

    # The rest of a layer, each one hook away:
    #
    # def channels(self):      -> recall candidates the core does not find
    # def enrichers(self):     -> fetch data for the seeds and the candidates
    # def rerankers(self):     -> reorder or re-score the list, before or after the cache
    # def spaces(self):        -> a vector column of the layer's own
    # def jobs(self):          -> build work, run by `cine-rec layers build`
    #
    # async def setup(self, pool, config):    -> once, at startup
    # async def cache_token(self, pool):      -> changes when the layer's data does
''')

_MIGRATION = string.Template('''-- $layer's tables. `cine-rec layers migrate` runs this once, in one
-- transaction, and records it; a migration that ran never changes — add
-- 0002_<name>.sql and a Migration for it instead.
--
-- {t_${layer}__notes} resolves to the table wherever the schema map puts it:
-- ext_$layer.notes unless it is remapped.

CREATE SCHEMA IF NOT EXISTS ext_$layer;

CREATE TABLE IF NOT EXISTS {t_${layer}__notes} (
    tmdb_id    bigint  NOT NULL,
    media_type text    NOT NULL,
    note       text,
    PRIMARY KEY (tmdb_id, media_type)
);
''')

_TESTS = string.Template('''"""The layer's contract with the engine. Run with `pytest`."""

from cine_rec_engine.layers.testing import LayerContract

from $layer.layer import LAYER


class TestLayer(LayerContract):
    layer = LAYER
    fixtures = "synthetic"   # "demo" to run over the catalog's titles: needs DATABASE_URL
    # golden = "golden_ext.json"   # the layer's own record of its extension vectors
''')

_README = string.Template('''# cine-rec-layer-$layer

A layer for [cine-rec-engine](https://github.com/cine-labs/cine-rec-engine):
one feature so far — two titles made in the same language — and a table
of the layer's own. The engine loads it by name and nothing else.

| Path | What it is |
|---|---|
| `$layer/layer.py` | the layer: `LAYER`, on `LayerBase` |
| `$layer/migrations/0001_init.sql` | the layer's tables |
| `tests/test_contract.py` | the engine's contract with the layer |
| `pyproject.toml` | the package, and the entry point the engine finds it by |

## Develop

    pip install -e ".[dev]"
    pytest

`pytest` runs the contract on synthetic titles, with no database. To run
it over a real catalog, set `fixtures = "demo"` in `tests/test_contract.py`
and `DATABASE_URL` in the environment.

## Run it

    export CINE_REC_LAYERS=$layer
    cine-rec layers migrate             # once: the layer's tables
    cine-rec layers check               # what a server would load, and why not
    cine-rec layers explain 27205 155   # the feature on one pair, feature by feature

A server started with `CINE_REC_LAYERS=$layer` loads the layer with
everything else. Until its migrations ran it does not load — `check`
says so.

## Then

- The feature starts at weight 0 and changes no order. Give it one — the
  layer's `weights` in the layers config file — and look at what it does
  with `cine-rec layers explain`.
- Add what the layer needs, one hook at a time: `channels()`,
  `enrichers()`, `rerankers()`, `spaces()`, `jobs()`. Each has its checks
  in the contract.
- Raise `version` when the layer's data or its features change: the
  version enters the cache key, so nothing stale is served.
''')

#: Where each file goes, relative to the project folder; `$layer` is the
#: package, named after the layer.
FILES: Dict[str, string.Template] = {
    "pyproject.toml": _PYPROJECT,
    "README.md": _README,
    "$layer/__init__.py": _PACKAGE,
    "$layer/layer.py": _LAYER,
    "$layer/migrations/0001_init.sql": _MIGRATION,
    "tests/test_contract.py": _TESTS,
}


def check_name(name: str) -> None:
    """A layer's name is lower-case letters and underscores — its tables
    become placeholders, and those have no digits. A `LayerError` names
    what is wrong."""
    if not LAYER_NAME.fullmatch(name):
        raise LayerError(
            f"{name!r} is not a layer name: lower-case letters and underscores, starting"
            " with a letter")


def scaffold(name: str, into: Path) -> Path:
    """Write the project under `into` (which must not exist yet) and
    return its folder. The package inside is named after the layer."""
    check_name(name)
    values = {"layer": name, "engine_version": __version__}
    # Rendered first, every file: a template that cannot be rendered
    # leaves no half-written project behind.
    rendered = [(folder, text) for folder, text in (
        (string.Template(relative).substitute(values), template.substitute(values))
        for relative, template in FILES.items())]
    root = into / name
    for relative, text in rendered:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root
