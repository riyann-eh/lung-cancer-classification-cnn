"""
Central configuration for the whole project.

Every path and every training setting is defined here, so the rest of the code
never hardcodes a value. To change an experiment (for example the learning rate
or the image size), edit this file only.

IMPORTANT: import this module BEFORE importing TensorFlow/Keras. It sets
environment variables that Keras reads once, when it is first imported.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Folder locations (all relative to the project root, so the project can be
#    moved to another folder or drive without editing code)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "The IQ-OTHNCCD lung cancer dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_CSV = PROCESSED_DATA_DIR / "splits.csv"              # image -> train/val/test
EXCLUDED_CSV = PROCESSED_DATA_DIR / "excluded_images.csv"   # images left out, with reason
SPLIT_SUMMARY_JSON = PROCESSED_DATA_DIR / "split_summary.json"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
CONFUSION_DIR = OUTPUTS_DIR / "confusion_matrices"
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"

# Caches are kept inside the project (on the X: drive) instead of the user's
# home folder on C:. Keras stores downloaded ImageNet weights in KERAS_HOME.
CACHE_DIR = PROJECT_ROOT / ".cache"
os.environ.setdefault("KERAS_HOME", str(CACHE_DIR / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages

# ---------------------------------------------------------------------------
# 2. Classes
# ---------------------------------------------------------------------------
# The dataset folder names (including the original spelling "Bengin") mapped
# to clean class names. The order of CLASS_NAMES defines the label index:
# Benign = 0, Malignant = 1, Normal = 2. Never reorder it after training.
CLASS_FOLDERS = {
    "Bengin cases": "Benign",
    "Malignant cases": "Malignant",
    "Normal cases": "Normal",
}
CLASS_NAMES = ["Benign", "Malignant", "Normal"]
NUM_CLASSES = len(CLASS_NAMES)
MALIGNANT_INDEX = CLASS_NAMES.index("Malignant")

# ---------------------------------------------------------------------------
# 3. Image preprocessing
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224          # every image becomes 224 x 224 pixels
CHANNELS = 3              # grayscale copied into 3 channels (needed by MobileNetV2)
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
ALLOWED_UPLOAD_EXTENSIONS = (".png", ".jpg", ".jpeg")
MAX_UPLOAD_MB = 10
MIN_IMAGE_SIDE = 64       # reject tiny images that cannot contain a CT slice

# ---------------------------------------------------------------------------
# 4. Data splitting and leakage control
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
# Two images count as "near-identical" when their 32x32 thumbnails differ by
# less than 4% of the full brightness range on average. Near-identical images
# (usually neighbouring slices of the same scan) are kept in the same split.
THUMBNAIL_SIZE = 32
SIMILARITY_THRESHOLD = 0.04
# StratifiedGroupKFold folds: 1 of 7 folds (~14%) becomes the test set, then
# 1 of 6 folds of the remainder (~14% of all data) becomes the validation set.
TEST_FOLDS = 7
VALIDATION_FOLDS = 6

# ---------------------------------------------------------------------------
# 5. Data augmentation (training images only)
# ---------------------------------------------------------------------------
AUGMENT_ROTATION = 0.03      # fraction of a full circle: 0.03 * 360 = about 11 degrees
AUGMENT_ZOOM = 0.10          # zoom in or out by up to 10%
AUGMENT_TRANSLATION = 0.05   # shift by up to 5% of width/height
AUGMENT_CONTRAST = 0.10      # change contrast by up to 10%

# ---------------------------------------------------------------------------
# 6. Training settings
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10     # stop after 10 epochs without val_loss improvement
REDUCE_LR_PATIENCE = 4           # halve the learning rate after 4 epochs without improvement
REDUCE_LR_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-6

# Model A: custom CNN trained from scratch
CNN_EPOCHS = 45
CNN_LEARNING_RATE = 1e-3
# The CNN's validation loss is very noisy (one validation scan has 34 slices).
# With the shared patience of 4, the learning rate was halved at epochs 6, 10,
# 14 and 18 of an earlier run and the CNN stopped learning (training accuracy
# about 70%). The CNN therefore waits longer before reducing the learning rate,
# and early stopping may not stop it before CNN_MIN_EPOCHS.
CNN_REDUCE_LR_PATIENCE = 6
CNN_MIN_EPOCHS = 25
# BatchNormalization keeps running averages of the batch statistics and uses
# them at prediction time. The Keras default momentum (0.99) updates them too
# slowly for our ~24 batches per epoch: in the first training run the model
# predicted "Malignant" for every validation image. 0.9 tracks them faster.
CNN_BATCHNORM_MOMENTUM = 0.9

# Model B: MobileNetV2 transfer learning (two stages)
TRANSFER_HEAD_EPOCHS = 15          # stage 1: base frozen, train the new head
TRANSFER_HEAD_LEARNING_RATE = 1e-3
TRANSFER_FINE_TUNE_EPOCHS = 20     # stage 2: unfreeze the top of the base
TRANSFER_FINE_TUNE_LEARNING_RATE = 1e-5
TRANSFER_FINE_TUNE_LAYERS = 30     # how many top MobileNetV2 layers to unfreeze

# ---------------------------------------------------------------------------
# 7. Saved models and Grad-CAM target layers
# ---------------------------------------------------------------------------
# key -> settings for each model. The key is used in file names and on the
# command line, e.g. `python -m src.train --model cnn`.
MODELS = {
    "cnn": {
        "display_name": "Custom CNN",
        "path": MODELS_DIR / "custom_cnn.keras",
        "gradcam_layer": "block4_relu",   # last convolutional feature maps (28x28)
    },
    "mobilenetv2": {
        "display_name": "MobileNetV2 (transfer learning)",
        "path": MODELS_DIR / "mobilenetv2_transfer.keras",
        "gradcam_layer": "out_relu",      # last MobileNetV2 feature maps (7x7)
    },
}
LOGITS_LAYER = "logits"   # dense layer before softmax, used by Grad-CAM

# ---------------------------------------------------------------------------
# 8. Dataset citation (CC BY 4.0 requires attribution)
# ---------------------------------------------------------------------------
DATASET_NAME = "The IQ-OTH/NCCD lung cancer dataset"
DATASET_URL = "https://data.mendeley.com/datasets/bhmdr45bh2/4"
DATASET_CITATION = (
    "Alyasriy, H., & AL-Huseiny, M. (2023). The IQ-OTH/NCCD lung cancer dataset "
    "(Version 4) [Data set]. Mendeley Data. https://doi.org/10.17632/bhmdr45bh2.4"
)
DATASET_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"

DISCLAIMER = (
    "Academic machine learning experiment only. This system is NOT a medical device, "
    "has not been clinically validated, and must not be used to diagnose, screen or "
    "treat any person. Predictions are dataset categories produced by a model trained "
    "on a small public dataset, not medical diagnoses."
)


def ensure_output_dirs() -> None:
    """Create every output folder if it does not exist yet."""
    for folder in (PROCESSED_DATA_DIR, MODELS_DIR, GRAPHS_DIR, CONFUSION_DIR,
                   EVALUATION_DIR, GRADCAM_DIR, CACHE_DIR / "keras"):
        folder.mkdir(parents=True, exist_ok=True)
