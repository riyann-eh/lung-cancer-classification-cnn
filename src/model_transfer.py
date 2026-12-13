"""
Model B: transfer learning with MobileNetV2 pretrained on ImageNet.

Transfer learning reuses a network that already learned general visual
features (edges, textures, shapes) from 1.4 million ImageNet photos, and only
teaches it the new task. This needs far less data than training from scratch.

Architecture (input 224 x 224 x 3):

    Rescaling (0-255 -> -1..1, the scaling MobileNetV2 was trained with)
    MobileNetV2 convolutional base (ImageNet weights, no original classifier)
        -> last feature maps "out_relu": 7 x 7 x 1280
    GlobalAveragePooling -> Dropout 0.3
    Dense 3 ("logits") -> Softmax ("predictions")

Training happens in two stages (see src/train.py):
    Stage 1 (feature extraction): the base is frozen, only the new head learns.
    Stage 2 (fine-tuning): the top layers of the base are unfrozen and trained
            with a very small learning rate so the pretrained features adapt
            gently to CT images instead of being destroyed.
"""

from config import config as cfg

import keras  # noqa: E402
from keras import layers  # noqa: E402


def build_mobilenetv2_model(input_shape=cfg.INPUT_SHAPE, num_classes: int = cfg.NUM_CLASSES,
                            weights: str | None = "imagenet"):
    """
    Create the transfer-learning model.

    Returns (model, base_model). `base_model` is needed during training to
    freeze and unfreeze the pretrained layers.

    weights="imagenet" downloads the pretrained weights (about 9 MB) into
    KERAS_HOME on first use. weights=None builds the same network with random
    weights, which is only useful for quick tests.

    The base is built directly on our tensor (input_tensor=...), so its layers
    become part of our model's graph. This lets Grad-CAM read the inner layer
    "out_relu" with model.get_layer("out_relu").
    """
    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_minus1_1")(inputs)

    base_model = keras.applications.MobileNetV2(
        input_tensor=x,
        include_top=False,     # drop the 1000-class ImageNet classifier
        weights=weights,
    )
    freeze_base(base_model)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(base_model.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    logits = layers.Dense(num_classes, name=cfg.LOGITS_LAYER)(x)
    outputs = layers.Activation("softmax", name="predictions")(logits)

    model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    return model, base_model


def freeze_base(base_model: keras.Model) -> None:
    """Stage 1: make every pretrained layer non-trainable (weights stay fixed)."""
    for layer in base_model.layers:
        layer.trainable = False


def unfreeze_top_layers(base_model: keras.Model, count: int = cfg.TRANSFER_FINE_TUNE_LAYERS) -> int:
    """
    Stage 2: unfreeze the last `count` layers of the base for fine-tuning.

    BatchNormalization layers stay frozen. They store averages computed on
    ImageNet; updating them with our small batches would make them noisy and
    can suddenly damage the pretrained features.

    Returns the number of layers that became trainable.
    """
    unfrozen = 0
    for layer in base_model.layers[-count:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
            unfrozen += 1
    return unfrozen


if __name__ == "__main__":
    model, base = build_mobilenetv2_model()
    model.summary(show_trainable=True)
