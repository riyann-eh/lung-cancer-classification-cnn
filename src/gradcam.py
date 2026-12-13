"""
Grad-CAM: Gradient-weighted Class Activation Mapping.

Grad-CAM answers: "which areas of the image increased the model's score for
the predicted class?" It does NOT show where cancer is. It shows what this
particular model relied on, which can be a lung region, but can also be an
irrelevant area such as the CT table or the image border.

Steps (for one image and one class c):
1. Run the image through the model and keep two things: the feature maps A
   of the last convolutional layer (e.g. 28 x 28 x 256 for the custom CNN)
   and the raw class score y_c (the logit, before softmax).
2. Compute the gradient dy_c/dA: for every feature-map pixel, how much the
   class score would change if that activation increased slightly.
3. Average the gradients over each feature map. This gives one importance
   weight alpha_k per feature map k.
4. Heatmap = ReLU( sum_k alpha_k * A_k ). ReLU keeps only regions that
   push the score UP.
5. Scale the heatmap to 0..1, resize it to the image size and overlay it.

Run `python -m src.gradcam` to save example figures for test images.
"""

import cv2
import numpy as np

from config import config as cfg

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402


def build_gradcam_model(model: keras.Model, layer_name: str) -> keras.Model:
    """A model with the same input that returns (feature maps, class logits)."""
    return keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.get_layer(cfg.LOGITS_LAYER).output],
    )


def compute_gradcam(gradcam_model: keras.Model, image_batch: np.ndarray,
                    class_index: int | None = None) -> tuple[np.ndarray, int]:
    """
    Return (heatmap with values 0..1, class index explained).

    image_batch: shape (1, 224, 224, 3), raw 0-255 pixels (as from preprocessing).
    class_index: which class to explain; default is the predicted class.
    """
    image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)

    # GradientTape records the forward pass so TensorFlow can compute gradients.
    with tf.GradientTape() as tape:
        feature_maps, logits = gradcam_model(image_tensor, training=False)
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        class_score = logits[:, class_index]

    gradients = tape.gradient(class_score, feature_maps)          # (1, h, w, k)
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))   # (k,)  = alpha_k
    heatmap = tf.reduce_sum(feature_maps[0] * channel_weights, axis=-1)  # (h, w)
    heatmap = tf.nn.relu(heatmap)

    max_value = float(tf.reduce_max(heatmap))
    if max_value > 0:
        heatmap = heatmap / max_value
    return heatmap.numpy().astype(np.float32), class_index


def heatmap_for_original(heatmap: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Resize a heatmap from the padded square model input to the original image.

    Preprocessing padded the image to a square before resizing it, so we first
    stretch the heatmap to that square, then cut away the padding bars.
    """
    side = max(height, width)
    square = cv2.resize(heatmap, (side, side), interpolation=cv2.INTER_LINEAR)
    top, left = (side - height) // 2, (side - width) // 2
    return square[top:top + height, left:left + width]


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """0..1 heatmap -> RGB image (blue = low influence, red = high influence)."""
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)  # OpenCV uses BGR
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend the coloured heatmap over the image. Both must have the same height/width."""
    colored = colorize_heatmap(heatmap).astype(np.float32)
    blended = (1 - alpha) * image_rgb.astype(np.float32) + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_example_figure(model_key: str, examples_per_class: int = 2) -> None:
    """Save a grid of original | heatmap | overlay for a few test images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from src.data_loader import get_split
    from src.preprocessing import prepare_single_image

    model = keras.models.load_model(cfg.MODELS[model_key]["path"])
    gradcam_model = build_gradcam_model(model, cfg.MODELS[model_key]["gradcam_layer"])

    test_table = get_split("test")
    chosen = pd.concat([test_table[test_table["label"] == name].head(examples_per_class)
                        for name in cfg.CLASS_NAMES])

    fig, axes = plt.subplots(len(chosen), 3, figsize=(10, 3.3 * len(chosen)))
    for row, (_, item) in zip(axes, chosen.iterrows()):
        image_bytes = (cfg.PROJECT_ROOT / item["path"]).read_bytes()
        batch = prepare_single_image(image_bytes)
        probabilities = model.predict(batch, verbose=0)[0]
        heatmap, class_index = compute_gradcam(gradcam_model, batch)

        original = cv2.cvtColor(cv2.imread(str(cfg.PROJECT_ROOT / item["path"]), cv2.IMREAD_GRAYSCALE),
                                cv2.COLOR_GRAY2RGB)
        full_heatmap = heatmap_for_original(heatmap, *original.shape[:2])
        row[0].imshow(original)
        row[0].set_title(f"True: {item['label']}", fontsize=10)
        row[1].imshow(full_heatmap, cmap="jet", vmin=0, vmax=1)
        row[1].set_title("Grad-CAM heatmap", fontsize=10)
        row[2].imshow(overlay_heatmap(original, full_heatmap))
        row[2].set_title(f"Predicted: {cfg.CLASS_NAMES[class_index]} "
                         f"({probabilities[class_index]:.0%})", fontsize=10)
        for axis in row:
            axis.axis("off")

    fig.suptitle(f"Grad-CAM examples (test set) - {cfg.MODELS[model_key]['display_name']}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))  # leave room for the title above the first row
    cfg.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.GRADCAM_DIR / f"{model_key}_gradcam_examples.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for key in cfg.MODELS:
        if cfg.MODELS[key]["path"].exists():
            save_example_figure(key)
            print(f"Saved {cfg.GRADCAM_DIR / f'{key}_gradcam_examples.png'}")
