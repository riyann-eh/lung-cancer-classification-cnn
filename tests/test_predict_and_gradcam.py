"""Tests for upload validation, prediction and Grad-CAM (src/predict.py, src/gradcam.py)."""

import numpy as np
import pytest

from config import config as cfg
from src.gradcam import build_gradcam_model, compute_gradcam, heatmap_for_original, overlay_heatmap
from src.model_cnn import build_custom_cnn
from src.predict import InvalidImageError, predict_with_explanation, validate_image
from tests.conftest import encode_png


@pytest.fixture(scope="module")
def untrained_cnn():
    model = build_custom_cnn()
    return model, build_gradcam_model(model, cfg.MODELS["cnn"]["gradcam_layer"])


@pytest.mark.parametrize("filename, data, message", [
    ("scan.gif", b"GIF89a", "Unsupported file type"),
    ("scan.png", b"", "empty"),
    ("scan.png", b"this is not an image", "not a readable image"),
    ("scan.png", encode_png(np.zeros((20, 20), dtype=np.uint8)), "too small"),
])
def test_invalid_uploads_are_rejected(filename, data, message):
    with pytest.raises(InvalidImageError, match=message):
        validate_image(filename, data)


def test_valid_upload_returns_rgb(random_ct_like_png):
    image = validate_image("slice.PNG", random_ct_like_png)
    assert image.shape == (256, 256, 3) and image.dtype == np.uint8


def test_prediction_and_gradcam_outputs(untrained_cnn, wide_gray_png):
    model, gradcam_model = untrained_cnn
    result = predict_with_explanation(model, gradcam_model, "slice.png", wide_gray_png)
    assert result["class_name"] in cfg.CLASS_NAMES
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["heatmap"].shape == (100, 200)          # matches the original image, not 224x224
    assert 0.0 <= result["heatmap"].min() and result["heatmap"].max() <= 1.0
    assert result["overlay"].shape == (100, 200, 3) and result["overlay"].dtype == np.uint8


def test_gradcam_helpers(untrained_cnn, random_ct_like_png):
    from src.preprocessing import prepare_single_image
    _, gradcam_model = untrained_cnn
    heatmap, class_index = compute_gradcam(gradcam_model, prepare_single_image(random_ct_like_png), 0)
    assert heatmap.shape == (28, 28) and class_index == 0
    resized = heatmap_for_original(heatmap, 404, 511)
    assert resized.shape == (404, 511)
    overlay = overlay_heatmap(np.zeros((404, 511, 3), dtype=np.uint8), resized)
    assert overlay.shape == (404, 511, 3)


@pytest.mark.parametrize("model_key", list(cfg.MODELS))
def test_trained_model_on_a_test_image(model_key):
    if not cfg.MODELS[model_key]["path"].exists() or not cfg.SPLITS_CSV.exists():
        pytest.skip("trained model or splits not available")
    from src.data_loader import get_split
    from src.predict import load_model
    model = load_model(model_key)
    gradcam_model = build_gradcam_model(model, cfg.MODELS[model_key]["gradcam_layer"])
    row = get_split("test").iloc[0]
    result = predict_with_explanation(model, gradcam_model, row["filename"],
                                      (cfg.PROJECT_ROOT / row["path"]).read_bytes())
    assert result["class_name"] in cfg.CLASS_NAMES
    assert result["heatmap"].max() <= 1.0
