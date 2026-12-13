"""
Model A: a Convolutional Neural Network built from scratch.

Architecture (input 224 x 224 x 3):

    Rescaling (0-255 -> 0-1)
    Block 1: Conv 3x3, 32 filters  -> BatchNorm -> ReLU -> MaxPool 2x2   (224 -> 112)
    Block 2: Conv 3x3, 64 filters  -> BatchNorm -> ReLU -> MaxPool 2x2   (112 -> 56)
    Block 3: Conv 3x3, 128 filters -> BatchNorm -> ReLU -> MaxPool 2x2   (56 -> 28)
    Block 4: Conv 3x3, 256 filters -> BatchNorm -> ReLU -> MaxPool 2x2   (28 -> 14)
    GlobalAveragePooling -> Dropout 0.4 -> Dense 128 + ReLU -> Dropout 0.3
    Dense 3 ("logits") -> Softmax ("predictions")

Early blocks learn simple patterns (edges, brightness changes); later blocks
combine them into larger shapes (vessels, airways, nodule-like blobs).
Filters double while the image halves, so the network trades spatial detail
for richer descriptions of each region.
"""

from config import config as cfg

import keras  # noqa: E402
from keras import layers  # noqa: E402


def conv_block(x, filters: int, block_number: int):
    """
    One convolution block: Conv -> BatchNorm -> ReLU -> MaxPool.

    use_bias=False because BatchNormalization right after the convolution
    already adds its own learnable shift, so a bias would be redundant.
    """
    name = f"block{block_number}"
    x = layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(momentum=cfg.CNN_BATCHNORM_MOMENTUM, name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.MaxPooling2D(pool_size=2, name=f"{name}_pool")(x)
    return x


def build_custom_cnn(input_shape=cfg.INPUT_SHAPE, num_classes: int = cfg.NUM_CLASSES) -> keras.Model:
    """Create (but do not train or compile) the custom CNN."""
    inputs = keras.Input(shape=input_shape, name="image")

    # Normalization: pixel values 0-255 become 0-1. Small, similar-sized input
    # values keep the gradients stable and make training faster.
    x = layers.Rescaling(1.0 / 255, name="rescale_0_1")(inputs)

    for block_number, filters in enumerate([32, 64, 128, 256], start=1):
        x = conv_block(x, filters, block_number)

    # Average each of the 256 feature maps to one number (14x14 -> 1).
    # Far fewer weights than Flatten (256 vs 50,176 values), so less overfitting.
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)

    # Raw class scores (logits) are kept as a named layer because Grad-CAM
    # needs the score BEFORE softmax. Softmax turns scores into probabilities.
    logits = layers.Dense(num_classes, name=cfg.LOGITS_LAYER)(x)
    outputs = layers.Activation("softmax", name="predictions")(logits)

    return keras.Model(inputs, outputs, name="custom_cnn")


if __name__ == "__main__":
    build_custom_cnn().summary()
