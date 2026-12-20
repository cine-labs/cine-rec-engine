"""The layer's contract with the engine. Run with `pytest`."""

from cine_rec_engine.layers.testing import LayerContract

from same_language.layer import LAYER


class TestLayer(LayerContract):
    layer = LAYER
    fixtures = "synthetic"   # "demo" to run over the catalog's titles: needs DATABASE_URL
