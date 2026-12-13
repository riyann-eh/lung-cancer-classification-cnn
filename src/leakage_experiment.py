"""
Data-leakage demonstration: random split vs grouped split.

Usage (from the project root, after `python -m src.data_loader`):

    python -m src.leakage_experiment

Many published results on this dataset split the slices randomly. Because
neighbouring slices of one scan look almost the same, a random split puts
near-copies of the evaluation images into the training set, and the score
mostly measures memorisation.

This script trains the same quick model (MobileNetV2 with a frozen base,
head only, fixed number of epochs) twice:
    A) random image-level split of the development images (leaky)
    B) the project's grouped split (leakage-controlled)
and reports the accuracy on each held-out set. The TEST set is not used, so
this experiment cannot influence the final evaluation.

Output: outputs/evaluation/leakage_experiment.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from config import config as cfg

import keras  # noqa: E402

from src.data_loader import get_split, make_thumbnail  # noqa: E402
from src.model_transfer import build_mobilenetv2_model  # noqa: E402
from src.preprocessing import make_dataset  # noqa: E402
from src.train import compile_model, compute_class_weights  # noqa: E402

EPOCHS = 10


def near_copy_fraction(train_table: pd.DataFrame, heldout_table: pd.DataFrame) -> float:
    """Share of held-out images that have a near-identical image in the training set."""
    train_thumbs = np.stack([make_thumbnail(cfg.PROJECT_ROOT / p) for p in train_table["path"]])
    heldout_thumbs = np.stack([make_thumbnail(cfg.PROJECT_ROOT / p) for p in heldout_table["path"]])
    has_copy = [np.abs(train_thumbs - t).mean(axis=1).min() < cfg.SIMILARITY_THRESHOLD
                for t in heldout_thumbs]
    return float(np.mean(has_copy))


def run(train_table: pd.DataFrame, heldout_table: pd.DataFrame) -> dict:
    """Train the frozen-base MobileNetV2 head and score it on the held-out images."""
    keras.utils.set_random_seed(cfg.RANDOM_SEED)
    model, _ = build_mobilenetv2_model()
    compile_model(model, cfg.TRANSFER_HEAD_LEARNING_RATE)
    model.fit(make_dataset(train_table, training=True), epochs=EPOCHS,
              class_weight=compute_class_weights(train_table), verbose=2)

    probabilities = model.predict(make_dataset(heldout_table, training=False), verbose=0)
    y_true = heldout_table["label_index"].to_numpy()
    y_pred = probabilities.argmax(axis=1)
    return {
        "train_images": int(len(train_table)),
        "heldout_images": int(len(heldout_table)),
        "heldout_with_near_copy_in_training": round(near_copy_fraction(train_table, heldout_table), 3),
        "heldout_accuracy": round(float((y_true == y_pred).mean()), 4),
        "heldout_macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def main() -> None:
    train_table, val_table = get_split("train"), get_split("val")
    development = pd.concat([train_table, val_table], ignore_index=True)

    random_train, random_heldout = train_test_split(
        development, test_size=len(val_table), stratify=development["label_index"],
        random_state=cfg.RANDOM_SEED)

    results = {
        "description": ("MobileNetV2 head only (frozen ImageNet base), "
                        f"{EPOCHS} epochs, same settings for both splits; test set not used."),
        "random_split": run(random_train.reset_index(drop=True), random_heldout.reset_index(drop=True)),
        "grouped_split": run(train_table, val_table),
    }
    path = cfg.EVALUATION_DIR / "leakage_experiment.json"
    path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
