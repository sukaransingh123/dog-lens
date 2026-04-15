"""
Train classical SVM + k-NN artifacts from a Stanford Dogs-style dataset.

Expected structure:
  <dataset_root>/
    Images/
      n02085620-Chihuahua/
        Chihuahua_1.jpg
        ...
    Annotation/
      n02085620-Chihuahua/
        Chihuahua_1
        ...

This script:
  1. Loads images from the Images tree
  2. Optionally crops using Stanford Dogs XML bounding boxes
  3. Extracts 128-dim HOG features
  4. Trains SVM and k-NN
  5. Saves artifacts into models/classical/

The final app still uses the Google deep ensemble for real prediction.
These artifacts support the classical branch and presentation telemetry.
"""

import argparse
import json
import os
import pickle
import xml.etree.ElementTree as ET
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
CLASSICAL_HOG_SIZE = (128, 128)
CLASSICAL_FEATURE_DIM = 128


def parse_args():
    parser = argparse.ArgumentParser(description="Train classical SVM and k-NN models from Stanford Dogs-style data.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root containing Images/ and optionally Annotation/")
    parser.add_argument("--output-dir", default="models/classical", help="Where to write svm.pkl, knn.pkl, labels.json, metadata.json")
    parser.add_argument("--limit-per-class", type=int, default=0, help="Optional cap per class for faster experiments")
    parser.add_argument("--test-size", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--knn-neighbors", type=int, default=5, help="k for the k-NN classifier")
    return parser.parse_args()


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


def extract_hog_from_pil(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, CLASSICAL_HOG_SIZE, method=RESAMPLE)
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    hog = cv2.HOGDescriptor(
        _winSize=CLASSICAL_HOG_SIZE,
        _blockSize=(32, 32),
        _blockStride=(16, 16),
        _cellSize=(16, 16),
        _nbins=9,
    )
    feat = hog.compute(gray).flatten().astype(np.float32)
    if len(feat) >= CLASSICAL_FEATURE_DIM:
        return feat[:CLASSICAL_FEATURE_DIM]
    return np.pad(feat, (0, CLASSICAL_FEATURE_DIM - len(feat)))


def label_from_breed_folder(folder_name: str) -> str:
    if "-" in folder_name:
        return folder_name.split("-", 1)[1].replace("_", " ")
    return folder_name.replace("_", " ")


def load_dataset(dataset_root: str, limit_per_class: int):
    images_root = os.path.join(dataset_root, "Images")
    annotation_root = os.path.join(dataset_root, "Annotation")

    if not os.path.isdir(images_root):
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    features = []
    labels = []
    class_counts = Counter()

    breed_folders = sorted(entry for entry in os.listdir(images_root) if os.path.isdir(os.path.join(images_root, entry)))
    for breed_folder in breed_folders:
        breed_dir = os.path.join(images_root, breed_folder)
        files = sorted(
            file_name for file_name in os.listdir(breed_dir)
            if file_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        )
        if limit_per_class > 0:
            files = files[:limit_per_class]

        label = label_from_breed_folder(breed_folder)
        for file_name in files:
            image_path = os.path.join(breed_dir, file_name)
            with Image.open(image_path) as image:
                cropped = crop_from_annotation(image, annotation_path_for(annotation_root, breed_folder, file_name))
                features.append(extract_hog_from_pil(cropped))
                labels.append(label)
                class_counts[label] += 1

    if not features:
        raise RuntimeError("No training images found.")

    return np.vstack(features), labels, class_counts


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    X, labels, class_counts = load_dataset(args.dataset_root, args.limit_per_class)
    if len(set(labels)) < 2:
        raise RuntimeError("At least two breed classes are required to train SVM and k-NN.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    min_class_count = min(class_counts.values()) if class_counts else 0
    stratify = y if len(set(y)) > 1 and min_class_count >= 2 else None

    if args.test_size <= 0 or len(X) < 8:
        X_train, X_val, y_train, y_val = X, X, y, y
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=42,
            stratify=stratify,
        )

    svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", probability=True),
    )
    svm.fit(X_train, y_train)

    effective_k = max(1, min(args.knn_neighbors, len(X_train)))
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=effective_k),
    )
    knn.fit(X_train, y_train)

    svm_acc = float(svm.score(X_val, y_val))
    knn_acc = float(knn.score(X_val, y_val))

    with open(os.path.join(args.output_dir, "svm.pkl"), "wb") as svm_file:
        pickle.dump(svm, svm_file)
    with open(os.path.join(args.output_dir, "knn.pkl"), "wb") as knn_file:
        pickle.dump(knn, knn_file)
    with open(os.path.join(args.output_dir, "labels.json"), "w", encoding="utf-8") as labels_file:
        json.dump(list(encoder.classes_), labels_file, indent=2)

    metadata = {
        "source": "trained-artifacts",
        "dataset": os.path.abspath(args.dataset_root),
        "samples": int(len(X)),
        "classes": int(len(encoder.classes_)),
        "limit_per_class": int(args.limit_per_class),
        "svm_validation_accuracy": round(svm_acc, 4),
        "knn_validation_accuracy": round(knn_acc, 4),
        "knn_neighbors": int(effective_k),
        "feature_spec": {
            "type": "hog",
            "input_size": list(CLASSICAL_HOG_SIZE),
            "feature_dim": CLASSICAL_FEATURE_DIM,
            "block_size": [32, 32],
            "block_stride": [16, 16],
            "cell_size": [16, 16],
            "bins": 9,
        },
        "class_counts": dict(class_counts),
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    print("Classical model artifacts written to:", os.path.abspath(args.output_dir))
    print("SVM validation accuracy:", round(svm_acc, 4))
    print("k-NN validation accuracy:", round(knn_acc, 4))
    print("Classes:", len(encoder.classes_))
    print("Samples:", len(X))


if __name__ == "__main__":
    main()
