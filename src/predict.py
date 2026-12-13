"""
Single-image prediction: validation, classification and Grad-CAM.

Used by the Streamlit app, and also runnable from the command line:

    python -m src.predict --model cnn --image "path/to/slice.jpg"
    python -m src.predict --model mobilenetv2 --image "path/to/slice.png" --save-overlay out.png
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import config as cfg

import keras  # noqa: E402

from src.gradcam import build_gradcam_model, compute_gradcam, heatmap_for_original, overlay_heatmap  # noqa: E402
from src.preprocessing import prepare_single_image  # noqa: E402


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be used as an input image."""


def validate_image(filename: str, data: bytes) -> np.ndarray:
    """
    Check an uploaded file and return it as an RGB uint8 array for display.

    Checks: allowed extension, not empty, not too large, really a PNG/JPEG
    (the content is checked, not only the name), and big enough.
    """
    extension = Path(filename).suffix.lower()
    if extension not in cfg.ALLOWED_UPLOAD_EXTENSIONS:
        raise InvalidImageError(f"Unsupported file type '{extension}'. Use PNG or JPG.")
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > cfg.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(f"The file is larger than {cfg.MAX_UPLOAD_MB} MB.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()                        # detects truncated/corrupt files
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise InvalidImageError(f"File content is {image.format}, not PNG or JPEG.")
            gray = image.convert("L")             # same grayscale conversion idea as training
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError(f"The file is not a readable image ({error}).") from error

    width, height = gray.size
    if min(width, height) < cfg.MIN_IMAGE_SIDE:
        raise InvalidImageError(f"Image is too small ({width}x{height}). "
                                f"Minimum side is {cfg.MIN_IMAGE_SIDE} pixels.")
    return np.stack([np.asarray(gray)] * 3, axis=-1)


def load_model(model_key: str) -> keras.Model:
    path = cfg.MODELS[model_key]["path"]
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}. Run `python -m src.train --model {model_key}`.")
    return keras.models.load_model(path)


def classify(model: keras.Model, image_batch: np.ndarray) -> dict:
    """Return the predicted class, its probability, and all class probabilities."""
    probabilities = model.predict(image_batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return {
        "class_index": index,
        "class_name": cfg.CLASS_NAMES[index],
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(p) for name, p in zip(cfg.CLASS_NAMES, probabilities)},
    }


def predict_with_explanation(model: keras.Model, gradcam_model: keras.Model,
                             filename: str, data: bytes) -> dict:
    """Validate -> preprocess -> classify -> Grad-CAM. Everything the app displays."""
    original_rgb = validate_image(filename, data)
    batch = prepare_single_image(data)
    result = classify(model, batch)

    heatmap, _ = compute_gradcam(gradcam_model, batch, class_index=result["class_index"])
    full_heatmap = heatmap_for_original(heatmap, *original_rgb.shape[:2])
    result.update({
        "original": original_rgb,
        "heatmap": full_heatmap,
        "overlay": overlay_heatmap(original_rgb, full_heatmap),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one CT slice and explain it with Grad-CAM.")
    parser.add_argument("--model", choices=list(cfg.MODELS), default="cnn")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--save-overlay", type=Path, default=None)
    arguments = parser.parse_args()

    model = load_model(arguments.model)
    gradcam_model = build_gradcam_model(model, cfg.MODELS[arguments.model]["gradcam_layer"])
    result = predict_with_explanation(model, gradcam_model, arguments.image.name,
                                      arguments.image.read_bytes())

    printable = {k: result[k] for k in ("class_name", "confidence", "probabilities")}
    print(json.dumps(printable, indent=2))
    print("Note:", cfg.DISCLAIMER)
    if arguments.save_overlay:
        Image.fromarray(result["overlay"]).save(arguments.save_overlay)
        print(f"Grad-CAM overlay saved to {arguments.save_overlay}")


if __name__ == "__main__":
    main()
