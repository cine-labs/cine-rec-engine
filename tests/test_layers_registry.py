"""Loading layers (cine_rec_engine/layers/registry.py).

No database anywhere: `setup` gets a bare object for a pool, and the
installed packages are fakes swapped in for `importlib.metadata`.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from loguru import logger

from cine_rec_engine import layers
from cine_rec_engine.layers import (
    EmbeddingSpace,
    FeatureSpec,
    Job,
    LayerBase,
    LayerError,
    LayerRegistry,
)
from cine_rec_engine.layers import registry as reg
from layer_stubs import (
    KINDS,
    Channel,
    Enrich,
    FakeEntryPoint,
    Features,
    Rerank,
    StubLayer,
)

ENVS = (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG")

LAYER_FILE = '''
from cine_rec_engine.layers import FeatureSpec, LayerBase


class Mood(LayerBase):
    name = "mood"
    version = "0.1.0"


LAYER = Mood()
'''


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ENVS:
        monkeypatch.delenv(var, raising=False)
    # Nothing is installed unless a test says so.
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    layers.reset_registered()
    yield
    layers.reset_registered()


@pytest.fixture
def logs():
    messages = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler)


async def build(code=()):
    return await reg.build_registry(object(), code)


def install(monkeypatch, *targets):
    eps = [FakeEntryPoint(t.name, t) for t in targets]
    monkeypatch.setattr(reg, "_entry_points", lambda: eps)
    return eps


def write_layer(tmp_path, body: str = LAYER_FILE, name: str = "mood.py") -> str:
    path = tmp_path / name
    path.write_text(body)
    return f"{path}:LAYER"


# --- what gets enabled ---------------------------------------------------


async def test_nothing_enabled_builds_nothing_without_looking_at_whats_installed(
        monkeypatch):
    def boom():
        raise AssertionError("nothing installed should be looked at")

    monkeypatch.setattr(reg, "_entry_points", boom)
    registry = await build()
    assert registry is LayerRegistry.EMPTY
    assert registry.empty and registry.names == () and registry.features == ()


async def test_a_requested_name_that_is_not_installed_blocks_startup(monkeypatch, logs):
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    with pytest.raises(LayerError, match="'mood'"):
        await build()
    # Not strict: a warning, the name is remembered, the engine starts.
    monkeypatch.setenv(reg.ENV_STRICT, "0")
    registry = await build()
    assert registry.empty
    assert [(p.name, p.source) for p in registry.problems] == [("mood", "entry_point")]
    assert any("skipped mood" in m for m in logs)


async def test_only_an_enabled_package_is_imported(monkeypatch):
    mood, lang = StubLayer("mood"), StubLayer("lang")
    eps = install(monkeypatch, mood, lang)
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    registry = await build()
    assert registry.names == ("mood",)
    assert registry.layers[0].source == "entry_point"
    assert registry.layers[0].version == "1.0.0"
    assert (eps[0].loads, eps[1].loads) == (1, 0)


async def test_requested_names_load_in_their_order_and_dedupe(monkeypatch):
    eps = install(monkeypatch, StubLayer("mood"), StubLayer("lang"))
    monkeypatch.setenv(reg.ENV_LAYERS, "lang, mood ,lang")
    registry = await build()
    assert registry.names == ("lang", "mood")
    assert (eps[0].loads, eps[1].loads) == (1, 1)


async def test_star_loads_everything_installed_and_warns(monkeypatch, logs):
    install(monkeypatch, StubLayer("mood"), StubLayer("lang"))
    monkeypatch.setenv(reg.ENV_LAYERS, "*")
    registry = await build()
    assert registry.names == ("lang", "mood")  # by name: stable across machines
    assert any("development only" in m for m in logs)


async def test_a_broken_layer_under_star_never_blocks_startup(monkeypatch, logs):
    install(monkeypatch,
            FakeEntryPoint("bad", error=ImportError("boom")),
            StubLayer("lang"),
            StubLayer("ugly", api_version=99))
    monkeypatch.setenv(reg.ENV_LAYERS, "*")  # strict is the default
    registry = await build()
    assert registry.names == ("lang",)
    assert {p.name for p in registry.problems} == {"bad", "ugly"}
    assert sum("skipped" in m for m in logs) == 2


async def test_a_layer_enabled_by_name_that_fails_to_import_blocks_startup(monkeypatch):
    monkeypatch.setattr(reg, "_entry_points",
                        lambda: [FakeEntryPoint("bad", error=ImportError("boom"))])
    monkeypatch.setenv(reg.ENV_LAYERS, "bad")
    with pytest.raises(LayerError, match="ImportError\\('boom'\\)"):
        await build()


async def test_an_entry_point_key_must_be_the_layers_own_name(monkeypatch):
    monkeypatch.setattr(reg, "_entry_points",
                        lambda: [FakeEntryPoint("other", StubLayer("mood"))])
    monkeypatch.setenv(reg.ENV_LAYERS, "other")
    with pytest.raises(LayerError, match="loads a layer named 'mood'"):
        await build()


async def test_an_entry_point_may_name_the_layer_class(monkeypatch):
    mood = type("Mood", (LayerBase,), {"name": "mood", "version": "2.0.0"})
    install(monkeypatch, mood)
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    registry = await build()
    assert registry.names == ("mood",)
    assert registry.layers[0].version == "2.0.0"
    assert not isinstance(registry.layers[0].layer, type)


async def test_code_layers_need_no_environment_and_come_first(monkeypatch):
    alpha, beta = StubLayer("alpha"), StubLayer("beta")
    eps = install(monkeypatch, StubLayer("gamma"), StubLayer("beta"))
    layers.register(beta)
    registry = await reg.build_registry(None, [alpha])
    assert registry.names == ("alpha", "beta")
    assert registry.layers[1].source == "code"

    monkeypatch.setenv(reg.ENV_LAYERS, "gamma,beta")
    registry = await reg.build_registry(None, [alpha])
    assert registry.names == ("alpha", "beta", "gamma")
    # The installed "beta" is never imported: the one given in code wins.
    assert eps[1].loads == 0


async def test_the_same_layer_twice_loads_once():
    mood = StubLayer("mood")
    assert (await reg.build_registry(None, [mood, mood, mood])).names == ("mood",)


# --- files ---------------------------------------------------------------


async def test_a_layer_from_a_file_needs_its_name_enabled_like_any_other(
        monkeypatch, tmp_path):
    monkeypatch.setenv(reg.ENV_PATHS, write_layer(tmp_path))
    assert (await build()).empty  # named, but not enabled: the file is not imported
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    registry = await build()
    assert registry.names == ("mood",)
    assert registry.layers[0].source == "file"
    assert registry.layers[0].version == "0.1.0"


async def test_a_file_wins_over_an_installed_layer_of_the_same_name(
        monkeypatch, tmp_path, logs):
    install(monkeypatch, StubLayer("mood", version="9.9.9"))
    monkeypatch.setenv(reg.ENV_PATHS, write_layer(tmp_path))
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    registry = await build()
    assert registry.layers[0].source == "file"
    assert registry.layers[0].version == "0.1.0"
    assert any("using the file" in m for m in logs)


@pytest.mark.parametrize("entry, fragment", [
    ("/no/such/file.py:LAYER", "does not exist"),
    ("mood.py", "path.py:NAME"),
])
async def test_a_path_entry_that_is_not_a_file_is_a_startup_error(monkeypatch, tmp_path, entry,
                                                                  fragment):
    monkeypatch.setenv(reg.ENV_PATHS, entry)
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    with pytest.raises(LayerError, match=fragment):
        await build()


async def test_a_file_that_raises_on_import_is_reported_and_retried(monkeypatch, tmp_path):
    entry = write_layer(tmp_path, "raise ValueError('half written')\n")
    monkeypatch.setenv(reg.ENV_PATHS, entry)
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    for _ in range(2):
        with pytest.raises(LayerError, match="failed to import: ValueError\\('half written'\\)"):
            await build()
    entry = write_layer(tmp_path, LAYER_FILE + "\n")  # fixed: loads on the next start
    monkeypatch.setenv(reg.ENV_PATHS, entry)
    assert (await build()).names == ("mood",)


async def test_a_file_without_the_named_attribute_is_a_startup_error(monkeypatch, tmp_path):
    monkeypatch.setenv(reg.ENV_PATHS, write_layer(tmp_path) .replace(":LAYER", ":NOPE"))
    monkeypatch.setenv(reg.ENV_LAYERS, "mood")
    with pytest.raises(LayerError, match="has no 'NOPE'"):
        await build()


# --- validation ----------------------------------------------------------


async def test_every_problem_of_a_layer_is_reported_together():
    broken = StubLayer(
        "Bad-Name", api_version=99,
        channels=(Channel("chan", order=3),),
        enrichers=(Enrich("data", scope="never"),),
        rerankers=(Rerank("later", stage="later"),),
    )
    with pytest.raises(LayerError, match="layers failed to load") as e:
        await reg.build_registry(None, [broken])
    message = str(e.value)
    for fragment in ("'Bad-Name'", "api_version 99", "order 3", "scope 'never'",
                     "stage 'later'"):
        assert fragment in message, fragment


async def test_two_layers_with_one_name_cannot_both_load():
    with pytest.raises(LayerError, match="named 'mood'"):
        await reg.build_registry(None, [StubLayer("mood"), StubLayer("mood")])


async def test_without_strict_the_bad_layer_is_skipped_and_the_others_stay(monkeypatch, logs):
    monkeypatch.setenv(reg.ENV_STRICT, "0")
    good, bad, also = StubLayer("good"), StubLayer("bad", version=""), StubLayer("also")
    registry = await reg.build_registry(None, [good, bad, also])
    assert registry.names == ("good", "also")
    assert [(p.name, p.source) for p in registry.problems] == [("bad", "code")]
    assert sum("skipped bad" in m for m in logs) == 1


@pytest.mark.parametrize("off", ["0", "false", "off", "no"])
async def test_every_spelling_of_not_strict(monkeypatch, off):
    monkeypatch.setenv(reg.ENV_STRICT, off)
    monkeypatch.setenv(reg.ENV_LAYERS, "nope")
    assert (await build()).empty


async def test_strict_is_the_default_when_the_variable_is_unset(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "nope")
    with pytest.raises(LayerError):
        await build()


def problems(layer):
    """Everything the registry would say about one layer on its own."""
    return "\n".join(reg.registry_problems([layer])[0])


def test_the_checks_name_the_component_and_the_rule():
    nan = float("nan")
    cases = [
        (StubLayer("mood", features=(Features(FeatureSpec("a", "l", 0.0), requires=("mood.v",)),)),
         "requires 'mood.v'"),
        (StubLayer("mood", features=(Features(FeatureSpec("Bad.Name", "l", 0.0)),)), "Bad.Name"),
        (StubLayer("mood", features=(Features(FeatureSpec("a", "l", nan)),)), "default_weight"),
        (StubLayer("mood", features=(Features(FeatureSpec("a", "", 0.0)),)), "label"),
        (StubLayer("mood", features=(Features(FeatureSpec("a", "l", 0.0, lo=2.0, hi=1.0)),)),
         "above hi"),
        (StubLayer("mood", features=(Features(FeatureSpec("a", "l", 0.0)),
                                     Features(FeatureSpec("a", "l", 0.0)))), "already declared"),
        (StubLayer("mood", channels=(Channel("chan", max_per_seed=0),)), "max_per_seed"),
        (StubLayer("mood", channels=(Channel("chan", gate_exempt="yes"),)), "gate_exempt"),
        (StubLayer("mood", channels=(Channel("chan"), Channel("chan"))), "declared twice"),
        (StubLayer("mood", enrichers=(Enrich("data", provides=()),)), "provides"),
        (StubLayer("mood", enrichers=(Enrich("data", provides=("a.vec",)),)), "provides"),
        (StubLayer("mood", rerankers=(Rerank("r", replaces="mmr"),)), "replaces"),
        (StubLayer("mood", spaces=(EmbeddingSpace("k", "Not A Column"),)), "column"),
        (StubLayer("mood", spaces=(EmbeddingSpace("k", "c", dim=0),)), "dim"),
        (StubLayer("mood", spaces=(EmbeddingSpace("9", "c"),)), "spaces()[0]: key '9'"),
    ]
    for layer, fragment in cases:
        assert fragment in problems(layer), (fragment, problems(layer))


def test_a_well_formed_layer_with_one_of_everything_has_no_problems():
    async def run(pool, since=None, config=None):
        return {}

    layer = StubLayer(
        "mood",
        features=(Features(FeatureSpec("style9", "a style", 0.0), requires=("mood.vec",)),),
        channels=(Channel("chan", order=100),),
        enrichers=(Enrich("data", provides=("vec",)),),
        rerankers=(Rerank("pass", replaces="core.mmr"),),
        spaces=(EmbeddingSpace("crew", "embedding_crew"),),
        migrations=(type("M", (), {"id": "0001_init", "sql": "SELECT 1"})(),),
        jobs=(Job("build", run),),
    )
    assert reg.layer_problems(layer) == []
    assert reg.registry_problems([layer]) == [[]]


def test_the_job_graph_must_have_an_order():
    async def run(pool, since=None, config=None):
        return {}

    cycle = (Job("a", run, ("b",)), Job("b", run, ("a",)))
    assert "dependency cycle" in problems(StubLayer("mood", jobs=cycle))
    missing = (Job("a", run, ("nope",)),)
    assert "'nope'" in problems(StubLayer("mood", jobs=missing))
    ordered = (Job("b", run, ("a",)), Job("a", run))
    assert reg.layer_problems(StubLayer("mood", jobs=ordered)) == []


def test_a_raising_hook_is_a_problem_not_a_crash():
    class Raising(StubLayer):
        def channels(self):
            raise RuntimeError("hook blew up")

    assert "channels() raised RuntimeError('hook blew up')" in problems(Raising("mood"))


def test_requires_is_resolved_across_layers_by_full_name():
    needs = StubLayer("mood", features=(
        Features(FeatureSpec("a", "l", 0.0), requires=("other.vec", "mood.own")),))
    gives = StubLayer("other", enrichers=(Enrich("data", provides=("vec",)),))
    assert reg.registry_problems([needs, gives])[1] == []
    mood_problems = reg.registry_problems([needs, gives])[0]
    assert len(mood_problems) == 1 and "requires 'mood.own'" in mood_problems[0]
    assert reg.registry_problems([needs])[0]  # without the other layer: both unmet


def test_two_layers_cannot_replace_one_core_part():
    a = StubLayer("a", rerankers=(Rerank("r1", replaces="core.mmr"),))
    b = StubLayer("b", rerankers=(Rerank("r2", replaces="core.mmr"),))
    c = StubLayer("c", rerankers=(Rerank("r3", replaces="core.dedup"),))
    assert reg.registry_problems([a, c]) == [[], []]
    second = reg.registry_problems([a, b])[1]
    assert second == ["rerankers()['r2'] replaces 'core.mmr', which 'a' already replaces"]


async def test_dropping_a_layer_rechecks_the_ones_that_stay(monkeypatch):
    async def refuse(pool, config):
        raise RuntimeError("table missing")

    needs = StubLayer("mood", features=(
        Features(FeatureSpec("a", "l", 0.0), requires=("other.vec",)),))
    gives = StubLayer("other", setup=refuse, enrichers=(Enrich("data", provides=("vec",)),))
    with pytest.raises(LayerError, match="setup failed") as e:
        await reg.build_registry(None, [needs, gives])
    assert "requires 'other.vec'" in str(e.value)  # the consequence is reported too
    monkeypatch.setenv(reg.ENV_STRICT, "0")
    registry = await reg.build_registry(None, [needs, gives])
    assert registry.names == ()
    assert sorted(p.name for p in registry.problems) == ["mood", "other"]


# --- setup, settings, components ------------------------------------------


async def test_setup_runs_once_per_layer_with_the_layers_own_config(monkeypatch, tmp_path):
    config = tmp_path / "layers.json"
    config.write_text(json.dumps({"mood": {
        "timeout_ms": 5, "weights": {"x": 1.0}, "config": {"k": 1}, "db_role": "reader",
    }}))
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(config))
    mood = StubLayer("mood")
    pool = object()
    registry = await reg.build_registry(pool, [mood])
    # The layer sees its own settings only, never the engine's keys.
    assert mood.setup_calls == [(pool, {"k": 1})]
    bound = registry.layers[0]
    assert bound.settings.timeout_ms == 5.0
    assert bound.settings.weights == {"mood.x": 1.0}
    assert bound.settings.db_role == "reader"
    assert bound.name == "mood" and bound.version == "1.0.0"


async def test_a_failing_setup_follows_the_strictness(monkeypatch):
    async def refuse(pool, config):
        raise RuntimeError("table missing")

    bad = StubLayer("bad", setup=refuse)
    with pytest.raises(LayerError, match="setup failed: RuntimeError\\('table missing'\\)"):
        await reg.build_registry(None, [bad])
    monkeypatch.setenv(reg.ENV_STRICT, "0")
    registry = await reg.build_registry(None, [bad, StubLayer("ok")])
    assert registry.names == ("ok",)
    assert [p.name for p in registry.problems] == ["bad"]


async def test_a_setup_hook_that_hangs_is_cut_off(monkeypatch):
    class NeverReturns(StubLayer):
        async def setup(self, pool, config):
            await asyncio.Event().wait()

    monkeypatch.setattr(reg, "SETUP_TIMEOUT_S", 0.01)
    with pytest.raises(LayerError, match="setup exceeded 0.01s"):
        await reg.build_registry(None, [NeverReturns("mood")])


async def test_a_layer_with_no_setup_hook_loads():
    class Bare:
        name, version, api_version = "mood", "1.0.0", 1
        reads_user_data = False

        def features(self):
            return ()

    assert (await reg.build_registry(None, [Bare()])).names == ("mood",)


async def test_a_sync_setup_hook_is_accepted():
    seen = []

    class SyncSetup(StubLayer):
        def setup(self, pool, config):
            seen.append(pool)

    await reg.build_registry("pool", [SyncSetup("mood")])
    assert seen == ["pool"]


async def test_the_components_are_flattened_with_their_owner():
    async def run(pool, since=None, config=None):
        return {}

    parts = dict(
        features=(Features(FeatureSpec("style", "a style", 0.0)),),
        channels=(Channel("chan"),),
        enrichers=(Enrich("data"),),
        rerankers=(Rerank("pass"),),
        spaces=(EmbeddingSpace("crew", "embedding_crew"),),
        migrations=(type("M", (), {"id": "0001_init", "sql": "SELECT 1"})(),),
        jobs=(Job("build", run),),
    )
    layer = StubLayer("mood", **parts)
    registry = await reg.build_registry(None, [layer])
    for kind in KINDS:
        entries = getattr(registry, kind)
        if kind == "spaces":  # bound, not bare: each carries its owner and its column
            assert [(s.bound.name, s.space) for s in entries] == [("mood", parts[kind][0])]
            continue
        assert [owner.name for owner, _ in entries] == ["mood"], kind
        assert entries[0][1] in parts[kind], kind


async def test_a_layer_that_declares_nothing_is_loaded_and_empty():
    registry = await reg.build_registry(None, [StubLayer("mood")])
    assert registry.names == ("mood",)
    assert not registry.empty
    for kind in KINDS:
        assert getattr(registry, kind) == ()


async def test_register_is_process_wide_and_the_same_layer_counts_once():
    mood = StubLayer("mood")
    layers.register(mood)
    layers.register(mood)
    for _ in range(2):  # every registry built after the call
        assert (await build()).names == ("mood",)
