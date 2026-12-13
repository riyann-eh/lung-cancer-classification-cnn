"""
Evaluate the trained models on the untouched test set and compare them.

Usage (from the project root, after training):

    python -m src.evaluate

The test images were never used for training, for choosing the best epoch,
or for tuning settings, so these numbers estimate performance on new images
from the SAME dataset (not on images from other hospitals or scanners).

Outputs (for each model key "cnn" and "mobilenetv2"):
    outputs/evaluation/<key>_metrics.json               all metrics
    outputs/evaluation/<key>_classification_report.csv  per-class precision/recall/F1
    outputs/evaluation/<key>_test_predictions.csv       prediction for every test image
    outputs/confusion_matrices/<key>_confusion_matrix.png
And for both models together:
    outputs/evaluation/model_comparison.csv
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from config import config as cfg

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from src.data_loader import get_split  # noqa: E402
from src.preprocessing import make_dataset  # noqa: E402


def load_trained_model(model_key: str) -> keras.Model:
    path = cfg.MODELS[model_key]["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python -m src.train --model {model_key}")
    return keras.models.load_model(path)


def predict_probabilities(model: keras.Model, table: pd.DataFrame) -> np.ndarray:
    """Class probabilities for every row of `table` (shape: images x classes)."""
    dataset = make_dataset(table, training=False)
    return model.predict(dataset, verbose=0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Accuracy alone can hide a model that ignores a small class, so we also
    report precision, recall and F1 for every class.

    Macro average   : simple mean over the 3 classes (every class counts equally).
    Weighted average: mean weighted by class size (dominated by large classes).
    """
    labels = list(range(cfg.NUM_CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    malignant = cfg.MALIGNANT_INDEX
    malignant_total = int(matrix[malignant].sum())
    malignant_missed = malignant_total - int(matrix[malignant, malignant])

    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(cfg.CLASS_NAMES)
        },
        # False negative (malignant): a malignant test image predicted as Benign or Normal.
        "malignant_false_negatives": malignant_missed,
        "malignant_test_images": malignant_total,
        "malignant_predicted_as": {cfg.CLASS_NAMES[j]: int(matrix[malignant, j]) for j in labels},
        "confusion_matrix": matrix.tolist(),
    }


def measure_inference_time(model: keras.Model, sample: np.ndarray, repeats: int = 20) -> float:
    """Average milliseconds to classify ONE image on this computer (CPU)."""
    model.predict(sample, verbose=0)  # warm-up call (first call builds the graph)
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(sample, verbose=0)
    return (time.perf_counter() - start) / repeats * 1000


def plot_confusion_matrix(matrix: np.ndarray, model_key: str) -> None:
    """Heatmap of counts; each cell also shows the percentage of its true-class row."""
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals > 0)
    annotations = np.array([[f"{matrix[i, j]}\n({percentages[i, j]:.0%})" for j in range(matrix.shape[1])]
                            for i in range(matrix.shape[0])])

    fig, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(percentages, annot=annotations, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=cfg.CLASS_NAMES, yticklabels=cfg.CLASS_NAMES, linewidths=0.5,
                linecolor="white", annot_kws={"fontsize": 12}, ax=axis)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"{cfg.MODELS[model_key]['display_name']}\nTest-set confusion matrix")
    fig.tight_layout()
    fig.savefig(cfg.CONFUSION_DIR / f"{model_key}_confusion_matrix.png", dpi=130)
    plt.close(fig)


def evaluate_model(model_key: str, test_table: pd.DataFrame) -> dict:
    """Predict the whole test set with one model and save every result file."""
    model = load_trained_model(model_key)
    probabilities = predict_probabilities(model, test_table)
    y_true = test_table["label_index"].to_numpy()
    y_pred = probabilities.argmax(axis=1)

    metrics = compute_metrics(y_true, y_pred)
    first_image = next(iter(make_dataset(test_table.head(1), training=False)))[0].numpy()
    metrics["inference_ms_per_image"] = round(measure_inference_time(model, first_image), 1)
    metrics["model"] = cfg.MODELS[model_key]["display_name"]

    (cfg.EVALUATION_DIR / f"{model_key}_metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, labels=list(range(cfg.NUM_CLASSES)),
                                   target_names=cfg.CLASS_NAMES, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().round(4).to_csv(
        cfg.EVALUATION_DIR / f"{model_key}_classification_report.csv")

    predictions = test_table[["path", "filename", "label"]].copy()
    predictions["predicted"] = [cfg.CLASS_NAMES[i] for i in y_pred]
    predictions["correct"] = predictions["label"] == predictions["predicted"]
    for i, name in enumerate(cfg.CLASS_NAMES):
        predictions[f"prob_{name.lower()}"] = probabilities[:, i].round(4)
    predictions.to_csv(cfg.EVALUATION_DIR / f"{model_key}_test_predictions.csv", index=False)

    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), model_key)
    print(classification_report(y_true, y_pred, target_names=cfg.CLASS_NAMES, digits=3, zero_division=0))
    return metrics


def build_comparison_table(results: dict) -> pd.DataFrame:
    """One row per metric, one column per model (all values from real runs)."""
    rows = {}
    for key, metrics in results.items():
        info_path = cfg.EVALUATION_DIR / f"{key}_training_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        params = info.get("parameters") or info.get("parameters_stage2") or {}
        rows[cfg.MODELS[key]["display_name"]] = {
            "Test accuracy": round(metrics["accuracy"], 4),
            "Macro precision": round(metrics["macro_precision"], 4),
            "Macro recall": round(metrics["macro_recall"], 4),
            "Macro F1-score": round(metrics["macro_f1"], 4),
            "Weighted F1-score": round(metrics["weighted_f1"], 4),
            "Benign recall": round(metrics["per_class"]["Benign"]["recall"], 4),
            "Malignant recall": round(metrics["per_class"]["Malignant"]["recall"], 4),
            "Normal recall": round(metrics["per_class"]["Normal"]["recall"], 4),
            "Malignant false negatives": f"{metrics['malignant_false_negatives']} of {metrics['malignant_test_images']}",
            "Total parameters": params.get("total", "n/a"),
            "Epochs run": info.get("epochs_run", "n/a"),
            "Training time (minutes, CPU)": round(info["training_seconds"] / 60, 1) if info else "n/a",
            "Inference time per image (ms, CPU)": metrics["inference_ms_per_image"],
        }
    return pd.DataFrame(rows)


def main() -> None:
    cfg.ensure_output_dirs()
    test_table = get_split("test")
    print(f"Test set: {len(test_table)} images "
          f"({test_table['label'].value_counts().to_dict()})")

    results = {}
    for key in cfg.MODELS:
        if not cfg.MODELS[key]["path"].exists():
            print(f"Skipping {key}: no trained model found.")
            continue
        print(f"\n=== {cfg.MODELS[key]['display_name']} ===")
        results[key] = evaluate_model(key, test_table)

    if results:
        comparison = build_comparison_table(results)
        comparison.to_csv(cfg.EVALUATION_DIR / "model_comparison.csv")
        print("\n", comparison.to_string())


if __name__ == "__main__":
    main()
