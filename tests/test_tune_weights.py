"""Offline tests for the public tuner (eval/tune_weights.py) and the
CINE_REC_WEIGHTS custom-artifact loader. The layers it fits are stubs, and
nothing here reaches a database; the tuner on the demo catalog is in the
integration suite."""

import importlib
import json
import os
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import tune_weights as tw  # noqa: E402

from cine_rec_engine import service as svc  # noqa: E402
from cine_rec_engine.layers import FeatureSpec, LayerError  # noqa: E402
from layer_stubs import Channel, Features, StubLayer  # noqa: E402


# ----------------------------------------------------------------- SGD

class TestFit:
    def _rows(self, n=400, dim=None, seed=13):
        dim = dim or len(tw.PUBLIC_FEATURES)
        rng = random.Random(seed)
        w_true = [rng.uniform(-2, 2) for _ in range(dim)]
        rows = []
        for _ in range(n):
            g = [rng.uniform(0, 1) for _ in range(dim)]
            b = [rng.uniform(0, 1) for _ in range(dim)]
            # label BY the true preference — the fit must recover its direction
            if sum(w * x for w, x in zip(w_true, g)) < \
                    sum(w * x for w, x in zip(w_true, b)):
                g, b = b, g
            rows.append((g, b))
        return rows, w_true

    def test_recovers_direction_of_true_weights(self):
        rows, w_true = self._rows()
        w = tw.fit(rows, alpha=0.0, epochs=400, init=[0.0] * len(w_true))
        # pairwise logistic identifies direction, not scale — compare
        # normalized vectors
        def unit(v):
            norm = sum(x * x for x in v) ** 0.5
            return [x / norm for x in v]
        assert sum(a * b for a, b in zip(unit(w), unit(w_true))) > 0.97

    def test_strong_l2_stays_near_init(self):
        rows, _ = self._rows(n=50)
        init = [1.0] * len(tw.PUBLIC_FEATURES)
        w = tw.fit(rows, alpha=1.0, epochs=200, init=list(init))
        assert max(abs(a - b) for a, b in zip(w, init)) < 0.2

    def test_accuracy_on_separable_data(self):
        # one feature fully separates good from bad
        rows = [([1.0] + [0.0] * 21, [0.0] * 22) for _ in range(60)]
        w = tw.fit(rows, alpha=0.0, epochs=100, init=[0.0] * 22)
        assert tw.pairwise_accuracy(w, rows) == 1.0

    def test_accuracy_empty_rows(self):
        assert tw.pairwise_accuracy([1.0] * 22, []) == 0.0


# ------------------------------------------------------------- judgments

def _write_judgments(tmp_path, lines):
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return str(p)


class TestJudgments:
    def _rec(self):
        return {"seed": [155, "movie"],
                "good": [[77, "movie"], [414906, "movie"]],
                "bad": [[634649, "movie"]]}

    def test_parse_and_expand(self, tmp_path):
        path = _write_judgments(tmp_path, [self._rec()])
        judgments = tw.load_judgments(path)
        trips = tw.expand_triplets(judgments)
        assert len(trips) == 2  # 2 good x 1 bad
        assert trips[0] == ((155, "movie"), (77, "movie"), (634649, "movie"))

    def test_missing_field_is_loud(self, tmp_path):
        rec = self._rec()
        del rec["bad"]
        with pytest.raises(SystemExit, match="missing 'bad'"):
            tw.load_judgments(_write_judgments(tmp_path, [rec]))

    def test_bad_media_type_is_loud(self, tmp_path):
        rec = self._rec()
        rec["seed"] = [155, "film"]
        with pytest.raises(SystemExit, match="seed must be"):
            tw.load_judgments(_write_judgments(tmp_path, [rec]))

    def test_empty_file_is_loud(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("\n\n")
        with pytest.raises(SystemExit, match="no judgment lines"):
            tw.load_judgments(str(p))


# ---------------------------------------------------------------- rows

def _ent(id_, mt="movie", year=2000):
    return {
        "id": id_, "media_type": mt, "title": f"t{id_}", "title_en": f"t{id_}",
        "genres": ["Action"], "keywords": ["heist"], "cast_ids": [1, 2],
        "cast_list": ["A", "B"], "director_ids": [5], "writer_ids": [],
        "composer_ids": [], "dp_ids": [], "companies": ["X"],
        "networks": [], "overview": "a bank heist thriller", "overview_en": None,
        "original_language": "en", "release_year": year, "vote_average": 7.0,
        "vote_count": 5000, "collection_id": None, "adult": False,
        "via": "genre", "rating": 7.0, "poster_path": None,
    }


class TestBuildRows:
    def test_rows_are_22_public_features(self):
        mat = {"info": {(1, "movie"): _ent(1), (2, "movie"): _ent(2, year=2010),
                        (3, "movie"): _ent(3, year=1990)},
               "enriched": {}, "sim": {}}
        trips = [((1, "movie"), (2, "movie"), (3, "movie"))]
        rows, dropped = tw.build_rows(trips, mat)
        assert dropped == 0 and len(rows) == 1
        assert len(rows[0][0]) == 22
        assert len(tw.PUBLIC_FEATURES) == 22
        # every name is one the bundled artifact schema knows
        bundled = set(json.loads(
            (Path(svc.__file__).parent / "weights.json").read_text()
        )["feature_names"])
        assert set(tw.PUBLIC_FEATURES) == bundled

    def test_missing_candidate_drops_triplet(self):
        mat = {"info": {(1, "movie"): _ent(1), (2, "movie"): _ent(2)},
               "enriched": {}, "sim": {}}
        trips = [((1, "movie"), (2, "movie"), (99, "movie"))]
        rows, dropped = tw.build_rows(trips, mat)
        assert rows == [] and dropped == 1

    def test_with_the_layers_a_row_is_the_22_and_what_they_add(self):
        mat = {"info": {(1, "movie"): _ent(1), (2, "movie"): _ent(2),
                        (4, "movie"): _ent(4)},
               "enriched": {}, "sim": {}}
        ext = {"names": ["mood.same_mood", "plain.f"], "layers": {"mood": "1.0.0"},
               "by_pair": {((1, "movie"), (2, "movie")): [1.0, 0.5],
                           ((1, "movie"), (4, "movie")): [0.0, 0.5]}}
        rows, dropped = tw.build_rows([((1, "movie"), (2, "movie"), (4, "movie"))],
                                      mat, ext)
        good, bad = rows[0]
        assert dropped == 0 and len(good) == 24 and len(bad) == 24
        assert good[22:] == [1.0, 0.5] and bad[22:] == [0.0, 0.5]

    def test_the_rows_stay_next_to_their_triplets_when_one_is_dropped(self):
        mat = {"info": {(i, "movie"): _ent(i) for i in (1, 2, 4)},
               "enriched": {}, "sim": {}}
        trips = [((1, "movie"), (99, "movie"), (4, "movie")),   # 99 is not in the catalog
                 ((2, "movie"), (4, "movie"), (1, "movie"))]
        rows, kept, dropped = tw.rows_with_keys(trips, mat)
        assert (dropped, len(rows)) == (1, 1) and kept == trips[1:]

        # The one row is its own seed's, under every shuffle of the split:
        # zipped against `trips` it sat under seed 1's triplet, and a split
        # holding out seed 2 came back with nothing to hold out.
        for seed in range(20):
            train, test, n_hold = tw.split_by_seed(kept, rows, 0.5, seed)
            assert n_hold == 1 and len(test) == 1 and train == []


class TestSplit:
    def test_holdout_excludes_whole_seeds(self):
        trips = [((s, "movie"), (10, "movie"), (20, "movie")) for s in range(10)]
        rows = [(i, i + 1) for i in range(10)]
        train, test, n_hold = tw.split_by_seed(trips, rows, 0.2, seed=7)
        assert n_hold == 2 and len(test) == 2 and len(train) == 8
        assert len(train) + len(test) == len(trips)


# ------------------------------------------------------------ blend tuning

def _rec(feats21, sims, fallback=0.0, key=None):
    return {"feats21": feats21, "sims": sims, "fallback": fallback,
            "key": key}


class TestDecompose:
    def test_roundtrip_is_exact_algebra(self):
        # w_cos * (sum(beta*s)/sum(beta)) == sum(gamma*s) when all gamma>0
        gamma = [0.6, 0.3, 0.1]
        cols = ["embedding_a", "embedding_b", "embedding_c"]
        beta, w_cos = tw.decompose(gamma, cols)
        s = [0.7, 0.4, 0.9]
        lhs = w_cos * sum(b * x for b, x in zip(beta.values(), s)) / sum(beta.values())
        rhs = sum(g * x for g, x in zip(gamma, s))
        assert abs(lhs - rhs) < 1e-12

    def test_negative_gamma_clipped_and_dropped(self):
        beta, w_cos = tw.decompose([0.5, -0.2, 0.0], ["a", "b", "c"])
        assert list(beta) == ["a"]
        assert beta["a"] == 0.5


class TestDeployableCosine:
    def test_renormalizes_over_seed_active_columns(self):
        beta = {"a": 2.0, "b": 1.0}
        rec = _rec([], {"a": 0.8, "b": 0.5})
        seed_has = {"a": {("s", "movie")}, "b": set()}  # seed holds only a
        got = tw.deployable_cosine(rec, ("s", "movie"), beta,
                                   ["a", "b"], seed_has)
        assert got == 0.8  # renormalized away from the missing column

    def test_candidate_missing_seed_column_falls_back(self):
        beta = {"a": 2.0, "b": 1.0}
        rec = _rec([], {"a": 0.8, "b": None}, fallback=0.31)
        seed_has = {"a": {("s", "movie")}, "b": {("s", "movie")}}
        got = tw.deployable_cosine(rec, ("s", "movie"), beta,
                                   ["a", "b"], seed_has)
        assert got == 0.31  # engine skips the pair -> text overlap

    def test_empty_beta_falls_back(self):
        rec = _rec([], {"a": 0.8}, fallback=0.2)
        got = tw.deployable_cosine(rec, ("s", "movie"), {}, ["a"], {})
        assert got == 0.2


class TestBlendEndToEnd:
    def test_informative_column_gets_the_weight(self):
        # two columns: col 'good' separates the pairs, col 'noise' is random
        rng = random.Random(3)
        records = []
        for i in range(120):
            g_good, b_good = 0.9, 0.1
            g_noise, b_noise = rng.random(), rng.random()
            records.append((
                ("s%d" % (i % 8), "movie"),
                _rec([0.0] * 21, {"embedding_good": g_good,
                                  "embedding_noise": g_noise}),
                _rec([0.0] * 21, {"embedding_good": b_good,
                                  "embedding_noise": b_noise}),
            ))
        cols = ["embedding_good", "embedding_noise"]
        h21 = tw._heuristic21()
        init = h21 + [1.0, 1.0]
        fitted = tw.fit(tw.expand_rows(records, cols), alpha=0.0,
                        epochs=400, init=init, dim=len(init))
        beta, w_cos = tw.decompose(fitted[len(h21):], cols)
        assert beta.get("embedding_good", 0) > beta.get("embedding_noise", 0)
        acc = tw.blend_model_accuracy(
            records, beta, cols, fitted[:len(h21)], w_cos,
            {"embedding_good": {r[0] for r in records},
             "embedding_noise": {r[0] for r in records}})
        assert acc == 1.0


class TestBlendRecords:
    def test_build_from_canned_mat(self):
        mat = {
            "info": {(1, "movie"): _ent(1), (2, "movie"): _ent(2, year=2010),
                     (3, "movie"): _ent(3, year=1990)},
            "enriched": {}, "sim": {},
            "sim_cols": {"embedding_a": {((1, "movie"), (2, "movie")): 0.8,
                                         ((1, "movie"), (3, "movie")): 0.2}},
            "seed_has_col": {"embedding_a": {(1, "movie")}},
        }
        trips = [((1, "movie"), (2, "movie"), (3, "movie"))]
        records, dropped, cols = tw.build_blend_records(
            trips, mat, ["embedding_a"])
        assert dropped == 0 and cols == ["embedding_a"]
        s, g, b = records[0]
        assert len(g["feats21"]) == 21
        assert g["sims"]["embedding_a"] == 0.8
        assert g["fallback"] >= 0.0  # text-overlap value fills the slot

    def test_missing_candidate_drops(self):
        mat = {"info": {(1, "movie"): _ent(1), (2, "movie"): _ent(2)},
               "enriched": {}, "sim": {}, "sim_cols": {},
               "seed_has_col": {}}
        trips = [((1, "movie"), (2, "movie"), (99, "movie"))]
        records, dropped, cols = tw.build_blend_records(trips, mat, [])
        assert records == [] and dropped == 1


class TestBlendColumnsValidation:
    def test_rejects_non_identifier(self):
        import asyncio
        with pytest.raises(SystemExit, match="invalid blend column"):
            asyncio.run(tw.discover_blend_columns(None, override='bad"col'))


# ------------------------------------------------- CINE_REC_WEIGHTS loader

@pytest.fixture(autouse=True)
def _restore_scorer(monkeypatch):
    import cine_rec_engine.config as cfg

    blend_before = dict(cfg.COSINE_BLEND)
    yield
    monkeypatch.delenv("CINE_REC_SCORER", raising=False)
    monkeypatch.delenv("REC_SCORER", raising=False)
    monkeypatch.delenv("CINE_REC_WEIGHTS", raising=False)
    cfg.COSINE_BLEND = blend_before
    importlib.reload(svc)


class TestCustomWeightsLoader:
    def test_custom_artifact_loads_and_blends(self, monkeypatch, tmp_path):
        art = tmp_path / "my.json"
        art.write_text(json.dumps({
            "model": "pairwise-logistic-sgd", "alpha": 1e-4, "triplets": 300,
            "feature_names": ["cosine_sim"],
            "weights": {"cosine_sim": 9.5, "bogus_feature": 1.0},
        }))
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(art))
        mod = importlib.reload(svc)
        assert mod.LEARNED_WEIGHTS["cosine_sim"] == 9.5          # custom wins
        assert mod.LEARNED_WEIGHTS["keyword_sim"] == \
            mod.HEURISTIC_WEIGHTS["keyword_sim"]                 # heuristic fills
        assert "bogus_feature" not in mod.LEARNED_WEIGHTS        # unknown dropped
        assert str(art) in mod.SCORER_SOURCE

    def test_broken_custom_path_falls_back_loudly(self, monkeypatch, caplog):
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", "/nonexistent/weights.json")
        mod = importlib.reload(svc)
        assert mod.LEARNED_WEIGHTS is None
        assert mod.ACTIVE_WEIGHTS is mod.HEURISTIC_WEIGHTS
        assert mod.SCORER_SOURCE == "heuristic"

    def test_learned_without_custom_path_is_bundled(self, monkeypatch):
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.delenv("CINE_REC_WEIGHTS", raising=False)
        mod = importlib.reload(svc)
        assert "bundled" in mod.SCORER_SOURCE

    def test_artifact_cosine_blend_is_applied(self, monkeypatch, tmp_path):
        import cine_rec_engine.config as cfg

        art = tmp_path / "my.json"
        art.write_text(json.dumps({
            "weights": {"cosine_sim": 9.5},
            "feature_names": ["cosine_sim"],
            "cosine_blend": {"embedding_minilm": 0.8, "embedding_legacy": 0.2,
                             "embedding_bad": 0.0},
        }))
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(art))
        importlib.reload(svc)
        # positive weights flow to the live module attribute; zero dropped
        assert cfg.COSINE_BLEND == {"embedding_minilm": 0.8, "embedding_legacy": 0.2}

    def test_artifact_without_blend_leaves_config_alone(self, monkeypatch, tmp_path):
        import cine_rec_engine.config as cfg

        art = tmp_path / "my.json"
        art.write_text(json.dumps(
            {"weights": {"cosine_sim": 9.5}, "feature_names": ["cosine_sim"]}))
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(art))
        before = dict(cfg.COSINE_BLEND)
        importlib.reload(svc)
        assert cfg.COSINE_BLEND == before

    def test_custom_ignored_without_learned_gate(self, monkeypatch, tmp_path):
        art = tmp_path / "my.json"
        art.write_text(json.dumps(
            {"weights": {"cosine_sim": 9.5}, "feature_names": ["cosine_sim"]}))
        monkeypatch.delenv("CINE_REC_SCORER", raising=False)
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(art))
        mod = importlib.reload(svc)
        assert mod.LEARNED_WEIGHTS is None
        assert mod.SCORER_SOURCE == "heuristic"


# ------------------------------------------------- the layers' features

MOODS = {1: "dark", 2: "dark", 3: "light", 4: "light", 5: "dark", 6: "light",
         7: "dark", 8: "light"}


class MoodEnrich:
    """An Enricher that knows each title's mood."""

    name = "mood"
    scope = "both"
    provides = frozenset({"mood"})

    async def enrich(self, ctx, keys):
        return {tuple(k.key if hasattr(k, "key") else k): {"mood": MOODS[k[0]]} for k in keys}


class SameMood:
    """1.0 when a seed and a candidate share the mood the Enricher wrote."""

    specs = (FeatureSpec("same_mood", "same mood", 0.0),)
    requires = frozenset({"mood.mood"})
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[1.0 if seed.ext.get("mood", {}).get("mood")
                  == cand.ext.get("mood", {}).get("mood") else 0.0]
                 for cand in cands] for seed in seeds]


def mood_layer(name="mood"):
    return StubLayer(name, enrichers=[MoodEnrich()], features=[SameMood()])


def mood_mat():
    return {"info": {(i, "movie"): _ent(i) for i in MOODS}, "enriched": {}, "sim": {}}


def mood_judgments():
    """Each title against two of its own mood (good) and two of the other (bad)."""
    return [{"seed": [s, "movie"],
             "good": [[g, "movie"] for g in MOODS if g != s and MOODS[g] == MOODS[s]][:2],
             "bad": [[b, "movie"] for b in MOODS if b != s and MOODS[b] != MOODS[s]][:2]}
            for s in MOODS]


class _NoPool:
    """What nothing here reaches for: no hook reads the database."""

    async def close(self):
        pass


def as_unset(monkeypatch, *names):
    """The variables are gone for the test — and again after it, whatever
    the test left in them. `run()` sets CINE_REC_LAYERS itself, and a
    `delenv` of a variable that is already absent records nothing to put
    back: set first, so that there is something to undo."""
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture
def no_layers(monkeypatch):
    """No layer from the environment, none left over from another test."""
    from cine_rec_engine.layers import registry

    as_unset(monkeypatch, registry.ENV_LAYERS, registry.ENV_PATHS, registry.ENV_STRICT,
             "CINE_REC_LAYERS_CONFIG", "CINE_REC_SCORER", "CINE_REC_WEIGHTS")
    registry.reset_registered()
    yield registry
    registry.reset_registered()


class TestLayerExtension:
    async def test_it_is_what_the_engine_adds_to_a_score_for_every_pair(self, no_layers):
        no_layers.register(mood_layer())
        loaded = await tw.load_layers(_NoPool())
        # a fit is not a request: nothing is cut short for being slow
        assert loaded.request_budget_ms == tw.OFFLINE_BUDGET_MS
        assert loaded.layers[0].settings.timeout_ms == tw.OFFLINE_BUDGET_MS
        judgments = mood_judgments()

        ext = await tw.layer_extension(_NoPool(), loaded, judgments, mood_mat())

        assert ext["names"] == ["mood.same_mood"]      # as a weights file names it
        assert ext["layers"] == {"mood": "1.0.0"}      # what it was computed with
        assert ext["failed"] == []                      # no hook failed, none was cut short
        assert ext["all_zero"] is False
        # every seed against every candidate the judgments name — good and bad
        # alike — and no pair they do not
        seeds = [tuple(j["seed"]) for j in judgments]
        cands = {tuple(c) for j in judgments for c in j["good"] + j["bad"]}
        assert set(ext["by_pair"]) == {(s, c) for s in seeds for c in cands}
        assert ext["by_pair"][((1, "movie"), (2, "movie"))] == [1.0]   # both dark
        assert ext["by_pair"][((1, "movie"), (3, "movie"))] == [0.0]   # dark and light

    async def test_a_pair_the_genre_gate_refuses_gets_nothing_from_the_layer(self, no_layers):
        no_layers.register(mood_layer())
        loaded = await tw.load_layers(_NoPool())
        mat = mood_mat()
        for i, genres in ((1, ["Action"]), (2, ["Comedy"])):  # same mood, no shared genre
            mat["info"][(i, "movie")] = {**_ent(i), "genres": genres, "via": None}

        ext = await tw.layer_extension(
            _NoPool(), loaded,
            [{"seed": [1, "movie"], "good": [[2, "movie"]], "bad": [[3, "movie"]]}], mat)

        assert ext["by_pair"][((1, "movie"), (2, "movie"))] == [0.0]

    async def test_a_hook_that_fails_leaves_zeros_and_says_so(self, no_layers):
        def broken(seeds, cands, pair):
            raise RuntimeError("model not loaded")

        no_layers.register(StubLayer("mood", enrichers=[MoodEnrich()],
                                     features=[Features(FeatureSpec("same_mood", "m", 0.0),
                                                        hook=broken)]))

        ext = await tw.layer_extension(
            _NoPool(), await tw.load_layers(_NoPool()), mood_judgments(), mood_mat())

        assert {tuple(values) for values in ext["by_pair"].values()} == {(0.0,)}
        assert ext["failed"] == ["mood/features: error"]
        assert ext["all_zero"] is True

    async def test_a_layer_that_brings_no_feature_brings_no_extension(self, no_layers):
        no_layers.register(StubLayer("relay", channels=[Channel("relay")]))
        loaded = await tw.load_layers(_NoPool())

        assert await tw.layer_extension(_NoPool(), loaded, mood_judgments(), mood_mat()) is None

    async def test_with_no_layer_enabled_there_is_nothing_to_load(self, no_layers):
        assert await tw.load_layers(_NoPool()) is None

    async def test_a_layer_that_cannot_load_stops_the_fit_as_it_would_a_server(
            self, no_layers, monkeypatch, capsys):
        no_layers.register(mood_layer())
        monkeypatch.setenv(no_layers.ENV_LAYERS, "mood,nosuch")

        with pytest.raises(LayerError, match="nosuch"):
            await tw.load_layers(_NoPool())

        # ...unless a server would have gone on without it
        monkeypatch.setenv(no_layers.ENV_STRICT, "0")
        loaded = await tw.load_layers(_NoPool())
        assert [bound.name for bound in loaded.layers] == ["mood"]
        assert "skipped nosuch" in capsys.readouterr().err


async def _no_pool(*_args, **_kw):
    return _NoPool()


async def _mood_features(pool, judgments, use_embeddings=True, blend_cols=None):
    return mood_mat()


async def _two_columns(pool, columns):
    return ["embedding_a", "embedding_b"]


class _Constant:
    """A feature that is 1.0 for every pair, whatever the titles."""

    specs = (FeatureSpec("f", "always one", 0.0),)
    requires = frozenset()
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[1.0] for _ in cands] for _ in seeds]


class TestRunWithLayers:
    @pytest.fixture
    def offline(self, monkeypatch, tmp_path):
        """No database: the pool, and the engine's own features, are canned."""
        monkeypatch.setattr(tw.asyncpg, "create_pool", _no_pool)
        monkeypatch.setattr(tw, "materialize", _mood_features)
        self.out = tmp_path / "w.json"
        self.judgments = _write_judgments(tmp_path, mood_judgments())

    def args(self, *more):
        return tw.build_parser().parse_args(
            ["--dsn", "postgresql://nowhere", "--judgments", self.judgments,
             "--out", str(self.out), "--min-pairs", "1", *more])

    def written(self):
        return json.loads(self.out.read_text())

    async def test_a_feature_the_judgments_agree_with_is_fitted_and_named_in_full(
            self, offline, no_layers, capsys):
        no_layers.register(mood_layer())

        assert await tw.run(self.args("--layers", "mood")) == 0

        art = self.written()
        assert art["feature_names"] == tw.PUBLIC_FEATURES + ["mood.same_mood"]
        assert set(art["weights"]) == set(art["feature_names"])
        assert art["weights"]["mood.same_mood"] > 0.5     # fitted from 0
        assert art["layers"] == {"mood": "1.0.0"}         # the version fitted against
        out = capsys.readouterr().out
        assert "layers: mood 1.0.0 — 1 feature(s) after the core's" in out
        assert "core alone on the same split:" in out
        assert "fitted layer weights: mood.same_mood +" in out

    async def test_a_layer_without_a_feature_is_fitted_around_and_said(
            self, offline, no_layers, capsys):
        no_layers.register(StubLayer("relay", channels=[Channel("relay")]))

        assert await tw.run(self.args("--layers", "relay")) == 0

        art = self.written()
        assert art["feature_names"] == tw.PUBLIC_FEATURES and "layers" not in art
        assert "layers: relay 1.0.0 — no feature to fit" in capsys.readouterr().out

    async def test_a_failed_hook_is_a_warning_not_a_weight_of_zero(
            self, offline, no_layers, capsys):
        def broken(seeds, cands, pair):
            raise RuntimeError("model not loaded")

        no_layers.register(StubLayer("mood", features=[
            Features(FeatureSpec("same_mood", "m", 0.0), hook=broken)]))

        assert await tw.run(self.args("--layers", "mood")) == 0

        assert self.written()["weights"]["mood.same_mood"] == 0.0
        err = capsys.readouterr().err
        assert "warning: a layer hook failed" in err
        assert "the layers' features are 0 on every pair" in err

    async def test_the_engine_reads_what_the_tuner_wrote(self, offline, no_layers, monkeypatch):
        no_layers.register(mood_layer())
        await tw.run(self.args("--layers", "mood"))
        fitted = self.written()["weights"]

        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(self.out))
        space = (await no_layers.build_registry(_NoPool())).feature_space

        assert list(space.ext_names) == ["mood.same_mood"]
        assert list(space.ext_weights) == [fitted["mood.same_mood"]]

    async def test_a_layer_the_judgments_do_not_support_stays_at_zero(self, offline, no_layers):
        """A feature that never differs between good and bad earns no weight."""
        no_layers.register(StubLayer("flat", features=[_Constant()]))
        await tw.run(self.args("--layers", "flat"))

        art = self.written()
        assert art["feature_names"][22:] == ["flat.f"]
        assert art["weights"]["flat.f"] == 0.0

    async def test_the_layers_the_environment_enables_are_fitted_unless_told_otherwise(
            self, offline, no_layers, monkeypatch):
        no_layers.register(mood_layer())
        monkeypatch.setenv(no_layers.ENV_LAYERS, "mood")

        assert await tw.run(self.args("--no-layers")) == 0
        art = self.written()
        assert art["feature_names"] == tw.PUBLIC_FEATURES and "layers" not in art

        assert await tw.run(self.args()) == 0              # the same environment, no flag
        assert self.written()["layers"] == {"mood": "1.0.0"}

    async def test_the_layers_flag_names_what_this_run_loads(self, offline, no_layers, monkeypatch):
        no_layers.register(mood_layer())
        monkeypatch.setenv(no_layers.ENV_LAYERS, "nosuch")  # what the shell had

        assert await tw.run(self.args("--layers", "mood")) == 0

        assert os.environ[no_layers.ENV_LAYERS] == "mood"
        assert self.written()["layers"] == {"mood": "1.0.0"}

    async def test_a_layer_that_cannot_load_ends_the_run_before_any_artifact(
            self, offline, no_layers, capsys):
        assert await tw.run(self.args("--layers", "nosuch")) == 2

        assert "error:" in capsys.readouterr().err
        assert not self.out.exists()

    async def test_the_blend_and_the_layers_are_fitted_in_separate_runs(
            self, offline, no_layers, monkeypatch, capsys):
        no_layers.register(mood_layer())
        monkeypatch.setattr(tw, "discover_blend_columns", _two_columns)

        assert await tw.run(self.args("--layers", "mood", "--tune-blend")) == 2

        assert "--no-layers" in capsys.readouterr().err
        assert not self.out.exists()

    def test_the_flags(self):
        args = tw.build_parser().parse_args([])
        assert (args.layers, args.no_layers) == (None, False)
        args = tw.build_parser().parse_args(["--layers", "mood,crew", "--no-layers"])
        assert (args.layers, args.no_layers) == ("mood,crew", True)
