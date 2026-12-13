"""Tests for dataset cleaning, grouping and splitting (src/data_loader.py)."""

import numpy as np
import pandas as pd
import pytest

from config import config as cfg
from src import data_loader as dl


def test_remove_exact_duplicates_keeps_first_copy():
    table = pd.DataFrame({"filename": ["a.jpg", "b.jpg", "c.jpg"], "md5": ["x", "x", "y"]})
    kept, removed = dl.remove_exact_duplicates(table)
    assert kept["filename"].tolist() == ["a.jpg", "c.jpg"]
    assert removed["reason"].iloc[0] == "exact duplicate of a.jpg"


def test_similarity_groups_chain_neighbours():
    # 0-1 close, 1-2 close, 3 far from all -> groups {0,1,2} and {3}
    distance = np.array([
        [0.00, 0.01, 0.10, 0.20],
        [0.01, 0.00, 0.02, 0.20],
        [0.10, 0.02, 0.00, 0.20],
        [0.20, 0.20, 0.20, 0.00],
    ], dtype=np.float32)
    groups = dl.assign_similarity_groups(distance, threshold=0.04)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_label_conflicts_are_removed():
    table = pd.DataFrame({"filename": ["a", "b", "c"], "label": ["Benign", "Normal", "Normal"]})
    distance = np.array([[0, 0.01, 0.5], [0.01, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float32)
    kept, kept_distance, removed = dl.remove_label_conflicts(table, distance, threshold=0.04)
    assert kept["filename"].tolist() == ["c"]
    assert sorted(removed["filename"]) == ["a", "b"]
    assert kept_distance.shape == (1, 1)


@pytest.mark.skipif(not cfg.SPLITS_CSV.exists(), reason="run `python -m src.data_loader` first")
def test_saved_splits_have_no_leakage():
    table = dl.load_splits()
    assert set(table["split"]) == {"train", "val", "test"}
    assert table["path"].is_unique
    dl.check_no_group_leakage(table)  # raises if a group is in two splits
    for split_name in ["train", "val", "test"]:
        assert set(table.loc[table["split"] == split_name, "label"]) == set(cfg.CLASS_NAMES)


@pytest.mark.skipif(not cfg.SPLITS_CSV.exists(), reason="run `python -m src.data_loader` first")
def test_thumbnail_of_real_image():
    first_path = cfg.PROJECT_ROOT / dl.load_splits()["path"].iloc[0]
    thumbnail = dl.make_thumbnail(first_path)
    assert thumbnail.shape == (cfg.THUMBNAIL_SIZE ** 2,)
    assert 0.0 <= thumbnail.min() and thumbnail.max() <= 1.0
