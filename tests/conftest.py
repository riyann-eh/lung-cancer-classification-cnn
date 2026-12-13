"""Shared test helpers."""

import io

import numpy as np
import pytest
from PIL import Image


def encode_png(array: np.ndarray) -> bytes:
    """Encode a uint8 array (H x W or H x W x 3) as PNG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def wide_gray_png() -> bytes:
    """A 100 x 200 image that is white everywhere (so padding bars are easy to detect)."""
    return encode_png(np.full((100, 200), 255, dtype=np.uint8))


@pytest.fixture
def random_ct_like_png() -> bytes:
    rng = np.random.default_rng(0)
    return encode_png(rng.integers(0, 256, size=(256, 256), dtype=np.uint8))
