"""
Image preprocessing and tf.data input pipelines.

The SAME function (`decode_and_resize`) prepares images for training,
evaluation and the Streamlit app. Using one function everywhere guarantees
that the model sees images prepared in exactly the same way at training time
and at prediction time.

Pixel scaling (normalization) is NOT done here. Each model contains its own
Rescaling layer, so a saved model accepts raw 0-255 pixels and cannot be fed
wrongly scaled data by mistake.
"""

import numpy as np
import pandas as pd

from config import config as cfg

import tensorflow as tf  # noqa: E402  (config must be imported before TensorFlow)
import keras  # noqa: E402


def decode_and_resize(image_bytes: tf.Tensor) -> tf.Tensor:
    """
    Turn encoded image bytes (JPG/PNG) into a 224 x 224 x 3 float tensor (0-255).

    Steps:
    1. Decode as 1 channel (grayscale). CT slices carry brightness only; any
       colour in an uploaded file is removed so every input looks alike.
    2. Resize with padding: the image is scaled to fit inside 224 x 224 while
       keeping its width/height ratio, and black bars fill the remaining
       space. Plain resizing would stretch wide images and distort anatomy.
    3. Copy the gray channel 3 times (R = G = B) because MobileNetV2 was
       pretrained on 3-channel colour images. Both models use the same input
       so they can be compared fairly.
    """
    image = tf.io.decode_image(image_bytes, channels=1, expand_animations=False)
    image = tf.cast(image, tf.float32)
    image = tf.image.resize_with_pad(image, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, antialias=True)
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = tf.image.grayscale_to_rgb(image)
    return image


def load_image(path: tf.Tensor) -> tf.Tensor:
    """Read an image file from disk and preprocess it."""
    return decode_and_resize(tf.io.read_file(path))


def build_augmentation() -> keras.Sequential:
    """
    Random, small, realistic changes applied to TRAINING images only.

    Each epoch the model sees slightly different versions of each image, which
    discourages memorising exact pixels (overfitting). Horizontal flips are
    deliberately not used: a mirrored chest CT shows impossible anatomy
    (the heart on the wrong side). Empty areas created by rotating/shifting are
    filled with black, like the background of a CT image.
    """
    return keras.Sequential(
        [
            keras.layers.RandomRotation(cfg.AUGMENT_ROTATION, fill_mode="constant", fill_value=0.0),
            keras.layers.RandomZoom(cfg.AUGMENT_ZOOM, fill_mode="constant", fill_value=0.0),
            keras.layers.RandomTranslation(cfg.AUGMENT_TRANSLATION, cfg.AUGMENT_TRANSLATION,
                                           fill_mode="constant", fill_value=0.0),
            keras.layers.RandomContrast(cfg.AUGMENT_CONTRAST, value_range=(0, 255)),
        ],
        name="augmentation",
    )


def make_dataset(table: pd.DataFrame, training: bool,
                 batch_size: int = cfg.BATCH_SIZE) -> tf.data.Dataset:
    """
    Build a tf.data pipeline that yields (images, one_hot_labels) batches.

    training=True  -> shuffle + augmentation (training split only)
    training=False -> fixed order, no augmentation (validation and test)
    """
    paths = [str(cfg.PROJECT_ROOT / p) for p in table["path"]]
    labels = tf.one_hot(table["label_index"].to_numpy(), depth=cfg.NUM_CLASSES)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=cfg.RANDOM_SEED, reshuffle_each_iteration=True)
    dataset = dataset.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)

    if training:
        augmentation = build_augmentation()
        dataset = dataset.map(lambda x, y: (augmentation(x, training=True), y),
                              num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def prepare_single_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess one uploaded image into a batch of shape (1, 224, 224, 3)."""
    image = decode_and_resize(tf.constant(image_bytes))
    return tf.expand_dims(image, axis=0).numpy()
