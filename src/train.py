"""
Train the two models on the same training/validation split.

Usage (from the project root):

    python -m src.train --model cnn           # Model A only
    python -m src.train --model mobilenetv2   # Model B only
    python -m src.train --model all           # both (default)
    python -m src.train --model cnn --epochs 2   # quick check with fewer epochs

Outputs:
    models/<model>.keras                         best model (lowest validation loss)
    outputs/evaluation/<key>_history.csv         loss/accuracy for every epoch
    outputs/evaluation/<key>_training_info.json  settings, timing, best epoch
    outputs/graphs/<key>_training_curves.png     accuracy and loss graphs
"""

import argparse
import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from config import config as cfg

import keras  # noqa: E402
import matplotlib  # noqa: E402
import tensorflow as tf  # noqa: E402

matplotlib.use("Agg")  # draw graphs to files without opening a window
import matplotlib.pyplot as plt  # noqa: E402

from src.data_loader import get_split  # noqa: E402
from src.model_cnn import build_custom_cnn  # noqa: E402
from src.model_transfer import build_mobilenetv2_model, unfreeze_top_layers  # noqa: E402
from src.preprocessing import make_dataset  # noqa: E402


def compile_model(model: keras.Model, learning_rate: float) -> None:
    """
    Adam optimizer: adjusts each weight using the gradient plus running
    averages of past gradients, so it needs little manual tuning.
    Categorical cross-entropy: the standard loss for choosing one of several
    classes; it is large when the model gives the true class a low probability.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def compute_class_weights(train_table: pd.DataFrame) -> dict[int, float]:
    """
    Give rare classes more weight in the loss.

    Benign has far fewer training images than Malignant. Without weights the
    model could mostly ignore Benign and still look accurate. 'balanced'
    weight = total images / (number of classes x images in that class).
    """
    labels = train_table["label_index"].to_numpy()
    classes = np.arange(cfg.NUM_CLASSES)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_callbacks(checkpoint_path, best_val_loss_so_far: float | None = None,
                    min_epochs: int = 0, reduce_lr_patience: int = cfg.REDUCE_LR_PATIENCE) -> list:
    """
    Callbacks are functions Keras runs at the end of every epoch.

    ModelCheckpoint  : save the model whenever validation loss reaches a new best.
    EarlyStopping    : stop when validation loss has not improved for a while,
                       then restore the best weights (prevents overfitting).
                       It is not allowed to stop before `min_epochs`.
    ReduceLROnPlateau: halve the learning rate when progress stalls, so the
                       optimizer can take smaller, more precise steps.
    """
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True,
            initial_value_threshold=best_val_loss_so_far, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, start_from_epoch=min_epochs, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=cfg.REDUCE_LR_FACTOR, patience=reduce_lr_patience,
            min_lr=cfg.MIN_LEARNING_RATE, verbose=1,
        ),
    ]


def count_parameters(model: keras.Model) -> dict[str, int]:
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    frozen = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    return {"total": trainable + frozen, "trainable": trainable, "non_trainable": frozen}


def train_custom_cnn(train_ds, val_ds, class_weights, epochs: int) -> tuple[dict, dict]:
    """Train Model A in a single stage. Returns (history, extra_info)."""
    model = build_custom_cnn()
    compile_model(model, cfg.CNN_LEARNING_RATE)
    model.summary()

    min_epochs = min(cfg.CNN_MIN_EPOCHS, epochs)
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weights,
        callbacks=build_callbacks(cfg.MODELS["cnn"]["path"], min_epochs=min_epochs,
                                  reduce_lr_patience=cfg.CNN_REDUCE_LR_PATIENCE), verbose=2,
    )
    info = {
        "learning_rate": cfg.CNN_LEARNING_RATE,
        "max_epochs": epochs,
        "min_epochs_before_early_stopping": min_epochs,
        "reduce_lr_patience": cfg.CNN_REDUCE_LR_PATIENCE,
        "batchnorm_momentum": cfg.CNN_BATCHNORM_MOMENTUM,
        "parameters": count_parameters(model),
    }
    return history.history, info


def train_transfer_model(train_ds, val_ds, class_weights,
                         head_epochs: int, fine_tune_epochs: int) -> tuple[dict, dict]:
    """Train Model B in two stages. Returns (combined history, extra_info)."""
    checkpoint_path = cfg.MODELS["mobilenetv2"]["path"]
    model, base_model = build_mobilenetv2_model()

    # Stage 1 - feature extraction: pretrained base frozen, only the head learns.
    compile_model(model, cfg.TRANSFER_HEAD_LEARNING_RATE)
    stage1_params = count_parameters(model)
    print(f"\nStage 1: training the new head only ({stage1_params['trainable']:,} trainable parameters)")
    stage1 = model.fit(
        train_ds, validation_data=val_ds, epochs=head_epochs, class_weight=class_weights,
        callbacks=build_callbacks(checkpoint_path), verbose=2,
    ).history
    best_stage1_loss = float(np.min(stage1["val_loss"]))
    stage1_epochs = len(stage1["loss"])

    # Stage 2 - fine-tuning: start from the best stage-1 weights (saved by the
    # checkpoint), unfreeze the top of the base and use a tiny learning rate.
    # The model must be compiled again after changing which layers are trainable.
    model.load_weights(str(checkpoint_path))
    unfrozen = unfreeze_top_layers(base_model)
    compile_model(model, cfg.TRANSFER_FINE_TUNE_LEARNING_RATE)
    stage2_params = count_parameters(model)
    print(f"\nStage 2: fine-tuning {unfrozen} top layers ({stage2_params['trainable']:,} trainable parameters)")
    stage2 = model.fit(
        train_ds, validation_data=val_ds,
        initial_epoch=stage1_epochs, epochs=stage1_epochs + fine_tune_epochs,
        class_weight=class_weights,
        # Only overwrite the saved model if stage 2 beats the best of stage 1.
        callbacks=build_callbacks(checkpoint_path, best_val_loss_so_far=best_stage1_loss),
        verbose=2,
    ).history

    history = {key: list(stage1.get(key, [])) + list(stage2.get(key, [])) for key in stage1}
    info = {
        "head_learning_rate": cfg.TRANSFER_HEAD_LEARNING_RATE,
        "fine_tune_learning_rate": cfg.TRANSFER_FINE_TUNE_LEARNING_RATE,
        "max_head_epochs": head_epochs,
        "max_fine_tune_epochs": fine_tune_epochs,
        "stage1_epochs_run": stage1_epochs,
        "fine_tune_start_epoch": stage1_epochs + 1,
        "fine_tuned_layers": unfrozen,
        "parameters_stage1": stage1_params,
        "parameters_stage2": stage2_params,
    }
    return history, info


def plot_history(history: dict, model_key: str, fine_tune_start: int | None = None) -> None:
    """Save training/validation accuracy and loss curves as one PNG."""
    epochs = np.arange(1, len(history["loss"]) + 1)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    title = cfg.MODELS[model_key]["display_name"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, label in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        axis.plot(epochs, history[metric], color="#1f4e8c", linewidth=2, label=f"Training {label.lower()}")
        axis.plot(epochs, history[f"val_{metric}"], color="#e07b1a", linewidth=2, label=f"Validation {label.lower()}")
        axis.axvline(best_epoch, color="#2e7d32", linestyle=":", label=f"Best epoch ({best_epoch})")
        if fine_tune_start:
            axis.axvline(fine_tune_start - 0.5, color="gray", linestyle="--", label="Fine-tuning starts")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.set_title(f"{title}: {label}")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(cfg.GRAPHS_DIR / f"{model_key}_training_curves.png", dpi=130)
    plt.close(fig)


def save_training_record(model_key: str, history: dict, info: dict, seconds: float,
                         class_weights: dict, train_count: int, val_count: int) -> None:
    """Write the epoch-by-epoch history (CSV) and a summary of the run (JSON)."""
    history_table = pd.DataFrame(history)
    history_table.insert(0, "epoch", np.arange(1, len(history_table) + 1))
    history_table.to_csv(cfg.EVALUATION_DIR / f"{model_key}_history.csv", index=False)

    best_index = int(np.argmin(history["val_loss"]))
    record = {
        "model": cfg.MODELS[model_key]["display_name"],
        "trained_on": datetime.now().isoformat(timespec="seconds"),
        "hardware": f"CPU only ({platform.machine()}, {os.cpu_count()} logical cores)",
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "training_seconds": round(seconds, 1),
        "epochs_run": len(history["loss"]),
        "best_epoch": best_index + 1,
        "best_val_loss": round(float(history["val_loss"][best_index]), 4),
        "val_accuracy_at_best_epoch": round(float(history["val_accuracy"][best_index]), 4),
        "train_accuracy_at_best_epoch": round(float(history["accuracy"][best_index]), 4),
        "batch_size": cfg.BATCH_SIZE,
        "image_size": cfg.IMAGE_SIZE,
        "train_images": train_count,
        "val_images": val_count,
        "class_weights": {cfg.CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()},
        **info,
    }
    path = cfg.EVALUATION_DIR / f"{model_key}_training_info.json"
    path.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


def train(model_key: str, epochs_override: int | None = None) -> None:
    """Load the data, train one model, then save its history and graphs."""
    cfg.ensure_output_dirs()
    keras.utils.set_random_seed(cfg.RANDOM_SEED)  # repeatable weight initialisation

    train_table, val_table = get_split("train"), get_split("val")
    train_ds = make_dataset(train_table, training=True)
    val_ds = make_dataset(val_table, training=False)   # never augmented
    class_weights = compute_class_weights(train_table)
    print(f"Training {model_key}: {len(train_table)} training / {len(val_table)} validation images")
    print("Class weights:", {cfg.CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()})

    start = time.perf_counter()
    if model_key == "cnn":
        history, info = train_custom_cnn(train_ds, val_ds, class_weights,
                                         epochs_override or cfg.CNN_EPOCHS)
        fine_tune_start = None
    else:
        history, info = train_transfer_model(
            train_ds, val_ds, class_weights,
            head_epochs=epochs_override or cfg.TRANSFER_HEAD_EPOCHS,
            fine_tune_epochs=epochs_override or cfg.TRANSFER_FINE_TUNE_EPOCHS,
        )
        fine_tune_start = info["fine_tune_start_epoch"]
    seconds = time.perf_counter() - start

    save_training_record(model_key, history, info, seconds, class_weights,
                         len(train_table), len(val_table))
    plot_history(history, model_key, fine_tune_start)
    print(f"Saved best model to {cfg.MODELS[model_key]['path']}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the lung CT classification models.")
    parser.add_argument("--model", choices=["cnn", "mobilenetv2", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override the number of epochs (per stage for MobileNetV2). For quick checks.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    keys = ["cnn", "mobilenetv2"] if arguments.model == "all" else [arguments.model]
    for key in keys:
        train(key, arguments.epochs)
