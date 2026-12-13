"""Tests for both model architectures, including saving and loading."""

import numpy as np
import pytest

from config import config as cfg
from src.model_cnn import build_custom_cnn
from src.model_transfer import build_mobilenetv2_model, unfreeze_top_layers

import keras  # noqa: E402


@pytest.fixture(scope="module")
def sample_batch():
    rng = np.random.default_rng(0)
    return rng.uniform(0, 255, size=(2, *cfg.INPUT_SHAPE)).astype("float32")


def test_custom_cnn_output_and_layers(sample_batch):
    model = build_custom_cnn()
    probabilities = model.predict(sample_batch, verbose=0)
    assert probabilities.shape == (2, cfg.NUM_CLASSES)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert model.get_layer(cfg.MODELS["cnn"]["gradcam_layer"]).output.shape[1:] == (28, 28, 256)
    assert model.count_params() == 423_139


def test_mobilenetv2_freeze_and_unfreeze(sample_batch):
    model, base = build_mobilenetv2_model(weights=None)  # random weights: fast, no download
    assert model.predict(sample_batch, verbose=0).shape == (2, cfg.NUM_CLASSES)
    assert model.get_layer(cfg.MODELS["mobilenetv2"]["gradcam_layer"]).output.shape[1:] == (7, 7, 1280)

    frozen_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert frozen_trainable == 1280 * cfg.NUM_CLASSES + cfg.NUM_CLASSES  # only the new head

    unfrozen = unfreeze_top_layers(base)
    assert unfrozen > 0
    assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) > frozen_trainable


def test_save_and_load_gives_same_predictions(tmp_path, sample_batch):
    model = build_custom_cnn()
    before = model.predict(sample_batch, verbose=0)
    path = tmp_path / "cnn.keras"
    model.save(path)
    after = keras.models.load_model(path).predict(sample_batch, verbose=0)
    assert np.allclose(before, after, atol=1e-6)
