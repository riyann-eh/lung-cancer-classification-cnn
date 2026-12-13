"""Tests for image preprocessing and the tf.data pipelines (src/preprocessing.py)."""

import numpy as np
import pytest

from config import config as cfg
from src import preprocessing as pp


def test_single_image_shape_channels_and_padding(wide_gray_png):
    batch = pp.prepare_single_image(wide_gray_png)
    assert batch.shape == (1, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, 3)
    image = batch[0]
    # gray copied to 3 identical channels
    assert np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 1], image[..., 2])
    # a 1:2 wide image keeps its proportions: black bars at top and bottom, white centre
    assert image[0].max() == 0 and image[-1].max() == 0
    assert image[cfg.IMAGE_SIZE // 2].min() > 250
    assert 0.0 <= image.min() and image.max() <= 255.0


def test_augmentation_keeps_shape_and_range():
    rng = np.random.default_rng(1)
    images = rng.uniform(0, 255, size=(4, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, 3)).astype("float32")
    augmented = pp.build_augmentation()(images, training=True).numpy()
    assert augmented.shape == images.shape
    assert not np.allclose(augmented, images)          # something changed
    assert augmented.min() >= -1e-3 and augmented.max() <= 255.0 + 1e-3


@pytest.mark.skipif(not cfg.SPLITS_CSV.exists(), reason="run `python -m src.data_loader` first")
def test_evaluation_pipeline_is_deterministic_and_not_augmented():
    from src.data_loader import get_split
    table = get_split("val").head(8)
    first = np.concatenate([x.numpy() for x, _ in pp.make_dataset(table, training=False)])
    second = np.concatenate([x.numpy() for x, _ in pp.make_dataset(table, training=False)])
    assert np.array_equal(first, second)
    direct = pp.prepare_single_image((cfg.PROJECT_ROOT / table["path"].iloc[0]).read_bytes())[0]
    assert np.allclose(first[0], direct)                # same preprocessing as the app uses
