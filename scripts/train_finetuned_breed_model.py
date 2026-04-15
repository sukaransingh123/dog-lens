"""
Train a fine-tuned dog-breed classifier from a Stanford Dogs-style dataset.

Expected structure:
  <dataset_root>/
    Images/
      n02085620-Chihuahua/
      ...
    Annotation/
      n02085620-Chihuahua/
      ...

Artifacts written to models/fine_tuned/:
  - breed_head.keras
  - labels.json
  - metadata.json

The main app can optionally load these artifacts as a refinement layer on top of
the existing Google ensemble. If the artifacts are missing, the app falls back
cleanly to the base ensemble.
"""

import argparse
import json
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
TARGET_SIZE = (224, 224)
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Train a fine-tuned MobileNetV2 breed head.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root containing Images/ and optionally Annotation/")
    parser.add_argument("--output-dir", default="models/fine_tuned", help="Where to write the fine-tuned model artifacts")
    parser.add_argument("--epochs", type=int, default=6, help="Head-training epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=3, help="Additional epochs after unfreezing part of the backbone")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size")
    parser.add_argument("--limit-per-class", type=int, default=0, help="Optional cap per class for faster experiments")
    parser.add_argument("--validation-split", type=float, default=0.15, help="Validation split ratio")
    return parser.parse_args()


def label_from_breed_folder(folder_name: str) -> str:
    if "-" in folder_name:
        return folder_name.split("-", 1)[1].replace("_", " ")
    return folder_name.replace("_", " ")


def annotation_path_for(annotation_root: str, breed_folder: str, image_file: str) -> str:
    stem = os.path.splitext(image_file)[0]
    return os.path.join(annotation_root, breed_folder, stem)


def crop_from_annotation(image: Image.Image, annotation_path: str) -> Image.Image:
    if not os.path.exists(annotation_path):
        return image

    try:
        tree = ET.parse(annotation_path)
        root = tree.getroot()
        boxes = []
        for obj in root.findall("object"):
            box = obj.find("bndbox")
            if box is None:
                continue
            xmin = int(float(box.findtext("xmin", default="0")))
            ymin = int(float(box.findtext("ymin", default="0")))
            xmax = int(float(box.findtext("xmax", default=str(image.width))))
            ymax = int(float(box.findtext("ymax", default=str(image.height))))
            boxes.append((xmin, ymin, xmax, ymax))

        if not boxes:
            return image

        xmin = min(box[0] for box in boxes)
        ymin = min(box[1] for box in boxes)
        xmax = max(box[2] for box in boxes)
        ymax = max(box[3] for box in boxes)
        return image.crop((max(0, xmin), max(0, ymin), min(image.width, xmax), min(image.height, ymax)))
    except Exception:
        return image


def load_image_array(image_path: str, annotation_path: str) -> np.ndarray:
    with Image.open(image_path) as image:
        cropped = crop_from_annotation(image, annotation_path)
        cropped = ImageOps.exif_transpose(cropped).convert("RGB")
        cropped = ImageOps.fit(cropped, TARGET_SIZE, method=RESAMPLE)
        return np.asarray(cropped, dtype=np.float32)


def load_dataset(dataset_root: str, limit_per_class: int):
    images_root = os.path.join(dataset_root, "Images")
    annotation_root = os.path.join(dataset_root, "Annotation")
    if not os.path.isdir(images_root):
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    X = []
    y = []
    class_counts = {}
    breed_folders = sorted(entry for entry in os.listdir(images_root) if os.path.isdir(os.path.join(images_root, entry)))
    for breed_folder in breed_folders:
        breed_dir = os.path.join(images_root, breed_folder)
        image_files = sorted(
            file_name for file_name in os.listdir(breed_dir)
            if file_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        )
        if limit_per_class > 0:
            image_files = image_files[:limit_per_class]

        label = label_from_breed_folder(breed_folder)
        class_counts[label] = len(image_files)
        for file_name in image_files:
            image_path = os.path.join(breed_dir, file_name)
            X.append(load_image_array(image_path, annotation_path_for(annotation_root, breed_folder, file_name)))
            y.append(label)

    if not X:
        raise RuntimeError("No images were found for fine-tuning.")

    return np.asarray(X, dtype=np.float32), np.asarray(y), class_counts


def make_datasets(X, y, labels, batch_size, validation_split):
    label_to_index = {label: idx for idx, label in enumerate(labels)}
    y_index = np.asarray([label_to_index[label] for label in y], dtype=np.int32)

    indices = list(range(len(X)))
    random.Random(SEED).shuffle(indices)
    X = X[indices]
    y_index = y_index[indices]

    split_at = int(len(X) * (1 - validation_split))
    split_at = min(max(split_at, 1), len(X) - 1) if len(X) > 1 else len(X)

    X_train, X_val = X[:split_at], X[split_at:]
    y_train, y_val = y_index[:split_at], y_index[split_at:]

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train), seed=SEED).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    if len(X_val):
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    else:
        val_ds = None

    return train_ds, val_ds, len(X_train), len(X_val)


def build_model(num_classes: int):
    inputs = tf.keras.Input(shape=(*TARGET_SIZE, 3))
    x = layers.Lambda(preprocess_input, name="mobilenet_preprocess")(inputs)
    base = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*TARGET_SIZE, 3),
        pooling="avg",
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="breed_head")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="doglens_fine_tuned_head")
    return model, base


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    X, y, class_counts = load_dataset(args.dataset_root, args.limit_per_class)
    labels = sorted(set(y.tolist()))
    train_ds, val_ds, train_count, val_count = make_datasets(
        X, y, labels, args.batch_size, args.validation_split
    )

    model, base = build_model(len(labels))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy" if val_ds is not None else "accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        final_history = fine_tune_history.history
    else:
        final_history = history.history

    model.save(os.path.join(args.output_dir, "breed_head.keras"))

    with open(os.path.join(args.output_dir, "labels.json"), "w", encoding="utf-8") as labels_file:
        json.dump(labels, labels_file, indent=2)

    metadata = {
        "source": "fine-tuned-artifacts",
        "dataset": os.path.abspath(args.dataset_root),
        "samples": int(len(X)),
        "train_samples": int(train_count),
        "validation_samples": int(val_count),
        "classes": int(len(labels)),
        "epochs": int(args.epochs),
        "fine_tune_epochs": int(args.fine_tune_epochs),
        "batch_size": int(args.batch_size),
        "input_size": list(TARGET_SIZE),
        "base_model": "MobileNetV2",
        "final_train_accuracy": round(float(final_history.get("accuracy", [0])[-1]), 4),
        "final_val_accuracy": round(float(final_history.get("val_accuracy", [0])[-1]), 4) if final_history.get("val_accuracy") else None,
        "class_counts": class_counts,
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    print("Fine-tuned artifacts written to:", os.path.abspath(args.output_dir))
    print("Classes:", len(labels))
    print("Samples:", len(X))
    print("Final train accuracy:", metadata["final_train_accuracy"])
    if metadata["final_val_accuracy"] is not None:
        print("Final validation accuracy:", metadata["final_val_accuracy"])


if __name__ == "__main__":
    main()
