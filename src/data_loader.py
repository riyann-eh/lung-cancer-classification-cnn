"""
Dataset discovery, cleaning and leakage-aware splitting.

Run once after downloading the dataset:

    python -m src.data_loader

It writes three files to data/processed/:
    splits.csv           one row per image used in the experiment, with its split
    excluded_images.csv  images left out of the experiment and the reason
    split_summary.json   image counts per split and class

Why this file is more than "read the folders":
The dataset has no patient IDs, so a random split could put two almost
identical neighbouring slices of the same scan into training AND testing.
The model would then be tested on images it has effectively already seen,
and the test score would be too optimistic (data leakage). We therefore group
near-identical images and keep every group inside a single split.
"""

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from config import config as cfg


def _file_number(path: Path) -> int:
    """Return the number inside a file name such as 'Malignant case (12).jpg'."""
    match = re.search(r"\((\d+)\)", path.name)
    return int(match.group(1)) if match else -1


def build_image_table(raw_dir: Path = cfg.RAW_DATA_DIR) -> pd.DataFrame:
    """List every image with its label, size and a fingerprint of its bytes."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {raw_dir}\n"
            "Download and extract the dataset first (see docs/DATASET_GUIDE.md)."
        )

    rows = []
    for folder_name, class_name in cfg.CLASS_FOLDERS.items():
        folder = raw_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected class folder is missing: {folder}")

        for path in sorted(folder.glob("*.jpg"), key=_file_number):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Could not read image: {path}")
            height, width = image.shape
            rows.append({
                "path": path.relative_to(cfg.PROJECT_ROOT).as_posix(),
                "filename": path.name,
                "label": class_name,
                "label_index": cfg.CLASS_NAMES.index(class_name),
                "width": width,
                "height": height,
                # MD5 of the file bytes: identical files have identical MD5 values
                "md5": hashlib.md5(path.read_bytes()).hexdigest(),
            })
    return pd.DataFrame(rows)


def remove_exact_duplicates(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the first copy of byte-identical files; return (kept, removed)."""
    is_duplicate = table.duplicated(subset="md5", keep="first")
    first_copy = table.drop_duplicates(subset="md5").set_index("md5")["filename"]

    removed = table[is_duplicate].copy()
    removed["reason"] = "exact duplicate of " + removed["md5"].map(first_copy)
    return table[~is_duplicate].reset_index(drop=True), removed


def make_thumbnail(image_path: Path, size: int = cfg.THUMBNAIL_SIZE) -> np.ndarray:
    """
    Shrink an image to a tiny grayscale square with values in [0, 1].

    The image is first padded to a square (so its shape is not distorted),
    then resized. Tiny thumbnails ignore small details and noise, which makes
    them good for spotting images that look almost the same.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    height, width = image.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = image
    small = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).ravel() / 255.0


def pairwise_thumbnail_distance(thumbnails: np.ndarray) -> np.ndarray:
    """
    Mean absolute pixel difference between every pair of thumbnails.

    distance[i, j] = 0.00 means identical, 0.04 means the thumbnails differ by
    4% of the brightness range on average.
    """
    count = len(thumbnails)
    distance = np.zeros((count, count), dtype=np.float32)
    for i in range(count):
        distance[i] = np.abs(thumbnails - thumbnails[i]).mean(axis=1)
    return distance


def remove_label_conflicts(table: pd.DataFrame, distance: np.ndarray,
                           threshold: float = cfg.SIMILARITY_THRESHOLD):
    """
    Exclude images that are near-identical to an image with a different label.

    If two images look the same but one is labelled Benign and the other
    Normal, we cannot know which label is correct, so neither is trusted.
    Returns (kept_table, kept_distance, removed_table).
    """
    labels = table["label"].to_numpy()
    close = distance < threshold
    np.fill_diagonal(close, False)
    different_label = labels[:, None] != labels[None, :]
    conflict_matrix = close & different_label
    has_conflict = conflict_matrix.any(axis=1)

    removed = table[has_conflict].copy()
    removed["reason"] = [
        "near-identical to differently labelled image(s): "
        + ", ".join(table["filename"].iloc[np.where(conflict_matrix[i])[0]])
        for i in np.where(has_conflict)[0]
    ]
    keep = ~has_conflict
    kept_table = table[keep].reset_index(drop=True)
    kept_distance = distance[np.ix_(keep, keep)]
    return kept_table, kept_distance, removed


def assign_similarity_groups(distance: np.ndarray,
                             threshold: float = cfg.SIMILARITY_THRESHOLD) -> np.ndarray:
    """
    Give every image a group number. Near-identical images share a group.

    We draw a link between every pair closer than the threshold, then find the
    connected components: if A is close to B and B is close to C, then A, B
    and C form one group even if A and C are not directly close. This chains
    neighbouring slices of a scan together, which approximates grouping by
    patient (the dataset has no patient IDs, so this is only an approximation).
    """
    links = csr_matrix(distance < threshold)
    _, group_ids = connected_components(links, directed=False)
    return group_ids


def split_by_group(table: pd.DataFrame, seed: int = cfg.RANDOM_SEED) -> pd.Series:
    """
    Assign each image to 'train', 'val' or 'test'.

    StratifiedGroupKFold keeps every group inside a single fold (no leakage)
    while trying to keep the class proportions of each fold similar to the
    whole dataset (stratification).
    """
    labels = table["label_index"].to_numpy()
    groups = table["group_id"].to_numpy()
    split = np.full(len(table), "train", dtype=object)

    test_splitter = StratifiedGroupKFold(n_splits=cfg.TEST_FOLDS, shuffle=True, random_state=seed)
    development_idx, test_idx = next(test_splitter.split(table, labels, groups))
    split[test_idx] = "test"

    val_splitter = StratifiedGroupKFold(n_splits=cfg.VALIDATION_FOLDS, shuffle=True, random_state=seed)
    _, val_rel_idx = next(val_splitter.split(
        table.iloc[development_idx], labels[development_idx], groups[development_idx]))
    split[development_idx[val_rel_idx]] = "val"
    return pd.Series(split, index=table.index, name="split")


def check_no_group_leakage(table: pd.DataFrame) -> None:
    """Raise an error if any similarity group appears in more than one split."""
    splits_per_group = table.groupby("group_id")["split"].nunique()
    leaking = splits_per_group[splits_per_group > 1]
    if not leaking.empty:
        raise AssertionError(f"Groups found in several splits: {list(leaking.index)}")


def summarise(table: pd.DataFrame, excluded: pd.DataFrame, total_found: int) -> dict:
    """Counts per split and class, saved as JSON for the docs and the app."""
    counts = table.pivot_table(index="split", columns="label", values="path",
                               aggfunc="count", fill_value=0)
    counts = counts.reindex(index=["train", "val", "test"], columns=cfg.CLASS_NAMES, fill_value=0)
    return {
        "images_found": int(total_found),
        "images_used": int(len(table)),
        "images_excluded": int(len(excluded)),
        "excluded_by_reason": {
            "exact_duplicate": int(excluded["reason"].str.startswith("exact duplicate").sum()),
            "label_conflict": int(excluded["reason"].str.startswith("near-identical").sum()),
        },
        "similarity_threshold": cfg.SIMILARITY_THRESHOLD,
        "similarity_groups": int(table["group_id"].nunique()),
        "largest_group_size": int(table["group_id"].value_counts().max()),
        "counts": {split: {cls: int(counts.loc[split, cls]) for cls in cfg.CLASS_NAMES}
                   for split in counts.index},
        "groups_per_split": {s: int(table.loc[table["split"] == s, "group_id"].nunique())
                             for s in ["train", "val", "test"]},
    }


def prepare_dataset() -> dict:
    """Full pipeline: list -> deduplicate -> remove conflicts -> group -> split -> save."""
    cfg.ensure_output_dirs()

    table = build_image_table()
    total_found = len(table)
    table, removed_duplicates = remove_exact_duplicates(table)

    thumbnails = np.stack([make_thumbnail(cfg.PROJECT_ROOT / p) for p in table["path"]])
    distance = pairwise_thumbnail_distance(thumbnails)
    table, distance, removed_conflicts = remove_label_conflicts(table, distance)

    table["group_id"] = assign_similarity_groups(distance)
    table["split"] = split_by_group(table)
    check_no_group_leakage(table)

    excluded = pd.concat([removed_duplicates, removed_conflicts], ignore_index=True)
    table.drop(columns="md5").to_csv(cfg.SPLITS_CSV, index=False)
    excluded[["path", "filename", "label", "reason"]].to_csv(cfg.EXCLUDED_CSV, index=False)

    summary = summarise(table, excluded, total_found)
    cfg.SPLIT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    return summary


def load_splits() -> pd.DataFrame:
    """Read data/processed/splits.csv (created by prepare_dataset)."""
    if not cfg.SPLITS_CSV.exists():
        raise FileNotFoundError(
            f"{cfg.SPLITS_CSV} not found. Run `python -m src.data_loader` first."
        )
    return pd.read_csv(cfg.SPLITS_CSV)


def get_split(split_name: str) -> pd.DataFrame:
    """Return the rows of one split: 'train', 'val' or 'test'."""
    table = load_splits()
    return table[table["split"] == split_name].reset_index(drop=True)


if __name__ == "__main__":
    result = prepare_dataset()
    print(json.dumps(result, indent=2))
