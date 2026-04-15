"""
DogLens V2 - Prediction Engine
==============================

Presentation-friendly pipeline:
  Step 1 : HOG feature extraction for classical CV telemetry
  Step 2 : SVM / k-NN proxy classifiers for sidebar diagnostics
  Step 3 : Google pre-trained ensemble (MobileNetV2 + EfficientNetB0)
  Step 4 : Test-time augmentation and confidence blending for more stable output
"""

import logging
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.imagenet_utils import decode_predictions
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("DogLens")
tf.get_logger().setLevel("ERROR")

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
TARGET_SIZE = (224, 224)
CLASSICAL_HOG_SIZE = (128, 128)
CLASSICAL_FEATURE_DIM = 128
CLASSICAL_MODEL_DIR = os.path.join("models", "classical")
CLASSICAL_SVM_PATH = os.path.join(CLASSICAL_MODEL_DIR, "svm.pkl")
CLASSICAL_KNN_PATH = os.path.join(CLASSICAL_MODEL_DIR, "knn.pkl")
CLASSICAL_LABELS_PATH = os.path.join(CLASSICAL_MODEL_DIR, "labels.json")
CLASSICAL_META_PATH = os.path.join(CLASSICAL_MODEL_DIR, "metadata.json")
FINE_TUNED_MODEL_DIR = os.path.join("models", "fine_tuned")
FINE_TUNED_MODEL_PATH = os.path.join(FINE_TUNED_MODEL_DIR, "breed_head.keras")
FINE_TUNED_LABELS_PATH = os.path.join(FINE_TUNED_MODEL_DIR, "labels.json")
FINE_TUNED_META_PATH = os.path.join(FINE_TUNED_MODEL_DIR, "metadata.json")
FINE_TUNED_WEIGHT = 0.42
ENSEMBLE_MODELS = [
    {
        "key": "mobilenet_v2",
        "label": "MobileNetV2",
        "weight": 0.55,
        "loader": MobileNetV2,
        "preprocess": mobilenet_preprocess,
    },
    {
        "key": "efficientnet_b0",
        "label": "EfficientNetB0",
        "weight": 0.45,
        "loader": EfficientNetB0,
        "preprocess": efficientnet_preprocess,
    },
]
STRICT_DOG_SIGNAL_MIN = 18
MIN_MODEL_DOG_SIGNAL = 25
DOG_SIGNAL_IF_NO_TOP_DOG = 45
MIX_RATIO_STRONG = 0.72
MIX_RATIO_MEDIUM = 0.6
MIX_COMBINED_MIN = 72
MIX_COMBINED_FALLBACK = 82
CAT_SYNSETS = {"n02123045", "n02123159", "n02123394", "n02123597", "n02124075"}
COMPETING_ANIMAL_TERMS = {
    "cat", "kitten", "lion", "tiger", "leopard", "jaguar", "cheetah", "lynx",
    "bear", "fox", "wolf", "coyote", "hyena", "rabbit", "hare", "horse",
    "deer", "goat", "sheep", "monkey", "chimpanzee", "gorilla",
}
OBJECT_ALERT_TERMS = {
    "chair", "table", "car", "truck", "bus", "bottle", "cup", "phone",
    "laptop", "keyboard", "clock", "book", "lamp", "remote", "toyshop",
}

BREED_ALIASES = {
    "Malinois": "Belgian Malinois",
    "Pekinese": "Pekingese",
    "Mexican Hairless": "Xoloitzcuintli",
    "Leonberg": "Leonberger",
    "Japanese Spaniel": "Japanese Chin",
}

MIX_ALIASES = {
    tuple(sorted(("Australian Shepherd", "Poodle"))): "Aussiedoodle",
    tuple(sorted(("Bernese Mountain Dog", "Poodle"))): "Bernedoodle",
    tuple(sorted(("Chihuahua", "Dachshund"))): "Chiweenie",
    tuple(sorted(("Cocker Spaniel", "Poodle"))): "Cockapoo",
    tuple(sorted(("French Bulldog", "Pug"))): "Frug",
    tuple(sorted(("German Shepherd", "Siberian Husky"))): "Shepsky",
    tuple(sorted(("Golden Retriever", "Poodle"))): "Goldendoodle",
    tuple(sorted(("Labrador Retriever", "Poodle"))): "Labradoodle",
    tuple(sorted(("Maltese Dog", "Poodle"))): "Maltipoo",
    tuple(sorted(("Pomeranian", "Siberian Husky"))): "Pomsky",
    tuple(sorted(("Pomeranian", "Poodle"))): "Pomapoo",
    tuple(sorted(("Yorkshire Terrier", "Poodle"))): "Yorkipoo",
}

DOG_SYNSETS = {
    "n02085620", "n02085782", "n02085936", "n02086079", "n02086240",
    "n02086646", "n02086910", "n02087046", "n02087394", "n02088094",
    "n02088238", "n02088364", "n02088466", "n02088632", "n02089078",
    "n02089867", "n02089973", "n02090379", "n02090622", "n02090721",
    "n02091032", "n02091134", "n02091244", "n02091467", "n02091635",
    "n02091831", "n02092002", "n02092339", "n02093256", "n02093428",
    "n02093647", "n02093754", "n02093859", "n02093991", "n02094114",
    "n02094258", "n02094433", "n02095314", "n02095570", "n02095889",
    "n02096051", "n02096177", "n02096294", "n02096437", "n02096585",
    "n02097047", "n02097130", "n02097209", "n02097298", "n02097474",
    "n02097658", "n02098105", "n02098286", "n02098413", "n02099267",
    "n02099429", "n02099601", "n02099712", "n02099849", "n02100236",
    "n02100583", "n02100735", "n02100877", "n02101006", "n02101388",
    "n02101556", "n02102040", "n02102177", "n02102318", "n02102480",
    "n02102973", "n02104029", "n02104365", "n02105056", "n02105162",
    "n02105251", "n02105412", "n02105505", "n02105641", "n02105855",
    "n02106030", "n02106166", "n02106382", "n02106550", "n02106662",
    "n02107142", "n02107312", "n02107574", "n02107683", "n02107908",
    "n02108000", "n02108089", "n02108422", "n02108551", "n02108915",
    "n02109047", "n02109525", "n02109961", "n02110063", "n02110185",
    "n02110627", "n02110806", "n02110958", "n02111129", "n02111277",
    "n02111500", "n02111889", "n02112018", "n02112137", "n02112350",
    "n02112706", "n02113023", "n02113186", "n02113624", "n02113712",
    "n02113799", "n02113978", "n02115641", "n02115913", "n02116738",
}

_DEFAULT_CARE = {
    "exercise": "Moderate - 30 to 60 min/day",
    "grooming": "Regular brushing recommended",
    "temperament": "Varies by individual",
    "diet": "Consult your vet for portions",
    "lifespan": "10 to 15 years",
    "fun_fact": "Every dog breed has a unique history shaped by centuries of selective breeding.",
}

CARE_DB = {
    "golden retriever": {"exercise": "High - 1 to 2 hrs/day", "grooming": "Weekly brushing, monthly bath", "temperament": "Friendly, reliable, trustworthy", "diet": "2 to 3 cups quality dry food/day", "lifespan": "10 to 12 years", "fun_fact": "Golden Retrievers were bred in the Scottish Highlands as hunting companions."},
    "labrador retriever": {"exercise": "High - 1 to 2 hrs/day", "grooming": "Minimal weekly brush", "temperament": "Outgoing, active, friendly", "diet": "2.5 to 3 cups dry food/day", "lifespan": "10 to 12 years", "fun_fact": "Labradors have been one of the world's most popular companion breeds for decades."},
    "german shepherd": {"exercise": "Very high - 2+ hrs/day", "grooming": "Twice-weekly brushing", "temperament": "Courageous, confident, smart", "diet": "3 to 4 cups dry food/day", "lifespan": "9 to 13 years", "fun_fact": "German Shepherds are used by police and military forces in over 60 countries."},
    "belgian malinois": {"exercise": "Very high - 2+ hrs/day", "grooming": "Low-maintenance short coat brushing", "temperament": "Alert, driven, intense", "diet": "High-protein portions matched to activity", "lifespan": "12 to 14 years", "fun_fact": "Belgian Malinois are prized for agility, speed, and advanced working-dog training."},
    "bulldog": {"exercise": "Low - 20 to 30 min/day", "grooming": "Daily face-fold cleaning", "temperament": "Calm, courageous, friendly", "diet": "1.5 to 2 cups dry food/day", "lifespan": "8 to 10 years", "fun_fact": "Bulldogs were originally bred for bull-baiting in medieval England."},
    "poodle": {"exercise": "High - 1 hr/day", "grooming": "Professional groom every 6 to 8 weeks", "temperament": "Active, proud, very smart", "diet": "1.5 to 3 cups depending on size", "lifespan": "10 to 18 years", "fun_fact": "Poodles are widely considered one of the most intelligent dog breeds."},
    "beagle": {"exercise": "Moderate - 1 hr/day", "grooming": "Weekly brushing", "temperament": "Curious, merry, friendly", "diet": "1 to 1.5 cups dry food/day", "lifespan": "10 to 15 years", "fun_fact": "Beagles have one of the best-developed senses of smell of any dog breed."},
    "chihuahua": {"exercise": "Low - 20 to 30 min/day", "grooming": "Minimal for smooth coat", "temperament": "Charming, sassy, loyal", "diet": "0.5 cup dry food/day", "lifespan": "14 to 16 years", "fun_fact": "Chihuahuas are the smallest recognized dog breed in the world."},
    "pomeranian": {"exercise": "Moderate - short bursts and play", "grooming": "Frequent brushing for the double coat", "temperament": "Bold, lively, extroverted", "diet": "Small-breed portions split into 2 meals", "lifespan": "12 to 16 years", "fun_fact": "Pomeranians descend from larger northern spitz sled dogs."},
    "siberian husky": {"exercise": "Very high - 2+ hrs/day", "grooming": "Weekly brushing with seasonal heavy shed", "temperament": "Outgoing, mischievous, loyal", "diet": "2 to 2.5 cups dry food/day", "lifespan": "12 to 14 years", "fun_fact": "Huskies can cover extraordinary distances in sled-dog racing conditions."},
    "rottweiler": {"exercise": "High - 1 to 2 hrs/day", "grooming": "Weekly brushing", "temperament": "Loyal, loving, confident guardian", "diet": "3 to 5 cups dry food/day", "lifespan": "9 to 10 years", "fun_fact": "Rottweilers are descendants of Roman drover dogs used to herd livestock."},
    "doberman": {"exercise": "Very high - 2 hrs/day", "grooming": "Minimal short-coat maintenance", "temperament": "Loyal, fearless, alert", "diet": "2.5 to 3.5 cups dry food/day", "lifespan": "10 to 12 years", "fun_fact": "The Doberman was bred by a German tax collector for personal protection."},
    "japanese chin": {"exercise": "Light to moderate indoor play", "grooming": "Silky coat brushing several times a week", "temperament": "Charming, playful, sensitive", "diet": "Small-breed measured portions", "lifespan": "10 to 12 years", "fun_fact": "Japanese Chins were treasured lap dogs in Asian royal courts."},
}

_DUMMY_BREEDS = [
    "Golden Retriever", "Labrador Retriever", "German Shepherd",
    "Bulldog", "Poodle", "Beagle", "Chihuahua", "Siberian Husky",
    "Rottweiler", "Doberman",
]

rng = np.random.default_rng(42)
_X_dummy = rng.random((200, 128))
_y_dummy = rng.integers(0, len(_DUMMY_BREEDS), 200)

_classical_meta = {
    "source": "demo-fallback",
    "dataset": "synthetic placeholders",
    "samples": int(len(_X_dummy)),
    "classes": len(_DUMMY_BREEDS),
}


def _load_classical_models():
    if (
        os.path.exists(CLASSICAL_SVM_PATH)
        and os.path.exists(CLASSICAL_KNN_PATH)
        and os.path.exists(CLASSICAL_LABELS_PATH)
    ):
        try:
            with open(CLASSICAL_SVM_PATH, "rb") as svm_file:
                svm = pickle.load(svm_file)
            with open(CLASSICAL_KNN_PATH, "rb") as knn_file:
                knn = pickle.load(knn_file)
            with open(CLASSICAL_LABELS_PATH, "r", encoding="utf-8") as labels_file:
                labels = json.load(labels_file)
            meta = {}
            if os.path.exists(CLASSICAL_META_PATH):
                with open(CLASSICAL_META_PATH, "r", encoding="utf-8") as meta_file:
                    meta = json.load(meta_file)
            log.info(
                "Loaded trained classical artifacts ✓ | dataset=%s samples=%s classes=%s",
                meta.get("dataset", "unknown"),
                meta.get("samples", "unknown"),
                meta.get("classes", len(labels)),
            )
            return svm, knn, labels, {**meta, "source": "trained-artifacts"}
        except Exception as exc:
            log.warning("Could not load trained classical artifacts, using fallback models: %s", exc)

    log.info("Training fallback SVM (RBF) on synthetic HOG feature space ...")
    svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
    svm.fit(_X_dummy, _y_dummy)

    log.info("Training fallback k-NN (k=5) on synthetic HOG feature space ...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(_X_dummy, _y_dummy)

    return svm, knn, _DUMMY_BREEDS, _classical_meta


_svm, _knn, _CLASSICAL_LABELS, _classical_meta = _load_classical_models()


def _load_fine_tuned_model():
    if not (os.path.exists(FINE_TUNED_MODEL_PATH) and os.path.exists(FINE_TUNED_LABELS_PATH)):
        return None, [], {"source": "standby", "status": "not-loaded"}

    try:
        model = tf.keras.models.load_model(
            FINE_TUNED_MODEL_PATH,
            custom_objects={"preprocess_input": mobilenet_preprocess, "mobilenet_preprocess": mobilenet_preprocess},
            compile=False,
        )
        with open(FINE_TUNED_LABELS_PATH, "r", encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
        meta = {}
        if os.path.exists(FINE_TUNED_META_PATH):
            with open(FINE_TUNED_META_PATH, "r", encoding="utf-8") as meta_file:
                meta = json.load(meta_file)
        log.info(
            "Loaded fine-tuned breed head ✓ | dataset=%s classes=%s",
            meta.get("dataset", "unknown"),
            meta.get("classes", len(labels)),
        )
        return model, labels, {**meta, "source": "active", "status": "loaded"}
    except Exception as exc:
        log.warning("Could not load fine-tuned breed model: %s", exc)
        return None, [], {"source": "error", "status": "failed-to-load", "error": str(exc)}


_fine_tuned_model, _FINE_TUNED_LABELS, _fine_tuned_meta = _load_fine_tuned_model()
_gradcam_layer_cache = {}

_deep_models = []
for spec in ENSEMBLE_MODELS:
    log.info("Loading %s weights ...", spec["label"])
    model = spec["loader"](weights="imagenet")
    _deep_models.append({**spec, "model": model})
    log.info("%s ready ✓", spec["label"])


def _canonicalize_breed(name: str) -> str:
    return BREED_ALIASES.get(name, name.replace("_", " ").title())


def _get_care(breed_name: str) -> dict:
    key = breed_name.lower().strip()
    if key in CARE_DB:
        return CARE_DB[key]
    for breed_key, values in CARE_DB.items():
        if breed_key in key or key in breed_key:
            return values
    return _DEFAULT_CARE.copy()


def _pair_key(breed_a: str, breed_b: str):
    return tuple(sorted((breed_a, breed_b)))


def _format_mix_label(breed_a: str, breed_b: str) -> str:
    alias = MIX_ALIASES.get(_pair_key(breed_a, breed_b))
    if alias:
        return f"{alias} ({breed_a} x {breed_b})"
    return f"{breed_a} x {breed_b} Mix"


def _build_mix_care(breed_a: str, breed_b: str) -> dict:
    care_a = _get_care(breed_a)
    care_b = _get_care(breed_b)
    return {
        "exercise": f"Between {breed_a} and {breed_b} activity levels. Expect a blend of: {care_a['exercise']} / {care_b['exercise']}.",
        "grooming": f"Mixed grooming profile. Check for coat traits from both: {care_a['grooming']} / {care_b['grooming']}.",
        "temperament": f"Often a blend of {care_a['temperament']} and {care_b['temperament']}.",
        "diet": f"Use portions appropriate for the dog's adult size and build. Parent references: {care_a['diet']} / {care_b['diet']}.",
        "lifespan": f"Often falls between the parent-breed ranges: {care_a['lifespan']} / {care_b['lifespan']}.",
        "fun_fact": f"Possible mix profile combining {breed_a} and {breed_b}. Mixed-breed dogs can inherit appearance and temperament traits from both sides.",
    }


def _build_mix_candidates(top_entries: list) -> list:
    mix_candidates = []
    window = top_entries[:4]

    for idx, first in enumerate(window):
        for second in window[idx + 1:]:
            combined = first["confidence"] + second["confidence"]
            balance = 1 - (abs(first["confidence"] - second["confidence"]) / max(combined, 1))
            score = round(min(99.0, combined * (0.68 + 0.32 * balance)), 1)
            mix_candidates.append({
                "label": _format_mix_label(first["breed"], second["breed"]),
                "confidence": score,
                "parents": [first["breed"], second["breed"]],
                "balance": round(balance * 100, 1),
                "care_tips": _build_mix_care(first["breed"], second["breed"]),
            })

    mix_candidates.sort(key=lambda item: item["confidence"], reverse=True)
    return mix_candidates[:3]


def _is_probable_mix(top_entries: list, agreement: float) -> bool:
    if len(top_entries) < 2:
        return False

    top_score = top_entries[0]["confidence"]
    second_score = top_entries[1]["confidence"]
    third_score = top_entries[2]["confidence"] if len(top_entries) > 2 else 0
    ratio = second_score / max(top_score, 1)
    combined = top_score + second_score

    return (
        (ratio >= MIX_RATIO_STRONG and combined >= MIX_COMBINED_MIN)
        or (ratio >= MIX_RATIO_MEDIUM and combined >= MIX_COMBINED_FALLBACK and agreement <= 50)
        or (ratio >= 0.5 and third_score >= 18 and agreement <= 50)
    )


def _extract_hog(image_path: str) -> np.ndarray:
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(image, CLASSICAL_HOG_SIZE, method=RESAMPLE)
            gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    except Exception:
        return rng.random(CLASSICAL_FEATURE_DIM)

    hog = cv2.HOGDescriptor(
        _winSize=CLASSICAL_HOG_SIZE,
        _blockSize=(32, 32),
        _blockStride=(16, 16),
        _cellSize=(16, 16),
        _nbins=9,
    )
    feat = hog.compute(gray).flatten()
    if len(feat) >= CLASSICAL_FEATURE_DIM:
        return feat[:CLASSICAL_FEATURE_DIM].astype(np.float64)
    return np.pad(feat, (0, CLASSICAL_FEATURE_DIM - len(feat))).astype(np.float64)


def _build_views(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    fitted = ImageOps.fit(image, TARGET_SIZE, method=RESAMPLE)
    mirrored = ImageOps.mirror(fitted)

    width, height = image.size
    short_edge = min(width, height)
    left = (width - short_edge) // 2
    top = (height - short_edge) // 2
    center_crop = image.crop((left, top, left + short_edge, top + short_edge)).resize(TARGET_SIZE, RESAMPLE)
    return [np.asarray(view, dtype=np.float32) for view in (fitted, mirrored, center_crop)]


def _term_signal(name: str, terms: set[str]) -> bool:
    normalized = name.replace("_", " ").lower()
    return any(term in normalized for term in terms)


def _find_last_conv_layer_name(model):
    cache_key = model.name
    if cache_key in _gradcam_layer_cache:
        return _gradcam_layer_cache[cache_key]

    for layer in reversed(model.layers):
        output_tensor = getattr(layer, "output", None)
        output_shape = getattr(output_tensor, "shape", None)
        if output_shape is None:
            output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            continue
        if len(output_shape) == 4:
            _gradcam_layer_cache[cache_key] = layer.name
            return layer.name

    _gradcam_layer_cache[cache_key] = None
    return None


def _compute_gradcam(model, processed_batch: np.ndarray, class_index: int):
    layer_name = _find_last_conv_layer_name(model)
    if not layer_name:
        return None

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    inputs = tf.convert_to_tensor(processed_batch[:1], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs, training=False)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    max_value = tf.reduce_max(heatmap)
    if float(max_value) <= 0:
        return None

    heatmap = heatmap / max_value
    return heatmap.numpy()


def _save_explainability_overlay(image_path: str, base_view: np.ndarray, heatmap: np.ndarray):
    if heatmap is None:
        return None

    resized_heatmap = cv2.resize(heatmap, TARGET_SIZE)
    resized_heatmap = np.clip(resized_heatmap, 0, 1)
    color_map = cv2.applyColorMap(np.uint8(resized_heatmap * 255), cv2.COLORMAP_JET)
    base_bgr = cv2.cvtColor(base_view.astype(np.uint8), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base_bgr, 0.62, color_map, 0.38, 0)

    image_path_obj = Path(image_path)
    output_name = f"{image_path_obj.stem}_focus.jpg"
    output_path = image_path_obj.with_name(output_name)
    cv2.imwrite(str(output_path), overlay)
    if "static" in output_path.parts:
        static_index = output_path.parts.index("static")
        relative = "/".join(output_path.parts[static_index + 1:])
        return f"/static/{relative}"
    return str(output_path)


def _run_fine_tuned_head(views: list[np.ndarray]):
    if _fine_tuned_model is None or not _FINE_TUNED_LABELS:
        return None

    batch = np.stack(views, axis=0)
    batch = mobilenet_preprocess(batch.copy())
    probs = _fine_tuned_model.predict(batch, verbose=0)
    avg_probs = np.mean(probs, axis=0)
    if avg_probs.ndim != 1 or len(avg_probs) != len(_FINE_TUNED_LABELS):
        return None

    top_indices = np.argsort(avg_probs)[::-1][:3]
    top = [
        {
            "breed": _canonicalize_breed(_FINE_TUNED_LABELS[idx]),
            "confidence": round(float(avg_probs[idx]) * 100, 1),
        }
        for idx in top_indices
    ]
    return {
        "label": "Fine-Tuned Breed Head",
        "top": top,
        "views": len(views),
        "primary": top[0]["breed"],
        "primary_confidence": top[0]["confidence"],
    }


def _blend_fine_tuned_scores(ensemble_scores, fine_tuned_result):
    if not fine_tuned_result:
        return ensemble_scores

    boosted = defaultdict(float, ensemble_scores)
    total = sum(item["confidence"] for item in fine_tuned_result["top"]) or 1
    for item in fine_tuned_result["top"]:
        boosted[(None, item["breed"])] += FINE_TUNED_WEIGHT * (item["confidence"] / total)
    return boosted


def _evaluate_dog_gate(model_summaries: list[dict]):
    cat_signal = round(sum(item.get("cat_score", 0.0) for item in model_summaries) / max(1, len(model_summaries)), 1)
    competitor_signal = round(sum(item.get("competitor_score", 0.0) for item in model_summaries) / max(1, len(model_summaries)), 1)
    object_signal = round(sum(item.get("object_score", 0.0) for item in model_summaries) / max(1, len(model_summaries)), 1)
    top_competitors = [item.get("overall_label") for item in model_summaries if not item.get("top_is_dog")]
    top_competitor = top_competitors[0] if top_competitors else "none"
    return {
        "cat_signal": cat_signal,
        "competitor_signal": competitor_signal,
        "object_signal": object_signal,
        "top_competitor": top_competitor,
    }


def _top_dummy_votes(probabilities: np.ndarray):
    top_idx = np.argsort(probabilities)[::-1][:3]
    return [
        {
            "breed": _CLASSICAL_LABELS[idx],
            "confidence": round(float(probabilities[idx]) * 100, 2),
        }
        for idx in top_idx
    ]


def _confidence_tier(score: float) -> str:
    if score >= 78:
        return "High confidence"
    if score >= 58:
        return "Good confidence"
    if score >= 40:
        return "Moderate confidence"
    return "Low confidence"


def predict_breed(image_path: str) -> dict:
    hog_feat = _extract_hog(image_path).reshape(1, -1)

    svm_proba = _svm.predict_proba(hog_feat)[0]
    svm_idx = int(np.argmax(svm_proba))
    svm_breed = _CLASSICAL_LABELS[svm_idx]
    svm_conf = round(float(svm_proba[svm_idx]) * 100, 2)
    svm_votes = _top_dummy_votes(svm_proba)
    svm_margin = round((svm_votes[0]["confidence"] - svm_votes[1]["confidence"]) if len(svm_votes) > 1 else svm_votes[0]["confidence"], 2)
    log.info("[SVM]  Predicted: %-30s confidence: %.1f%%", svm_breed, svm_conf)

    knn_proba = _knn.predict_proba(hog_feat)[0]
    knn_idx = int(np.argmax(knn_proba))
    knn_breed = _CLASSICAL_LABELS[knn_idx]
    knn_conf = round(float(knn_proba[knn_idx]) * 100, 2)
    knn_votes = _top_dummy_votes(knn_proba)
    knn_margin = round((knn_votes[0]["confidence"] - knn_votes[1]["confidence"]) if len(knn_votes) > 1 else knn_votes[0]["confidence"], 2)
    log.info("[k-NN] Predicted: %-30s confidence: %.1f%%", knn_breed, knn_conf)

    try:
        image = Image.open(image_path)
        views = _build_views(image)
        fine_tuned_result = _run_fine_tuned_head(views)

        ensemble_scores = defaultdict(float)
        model_summaries = []
        dog_top_count = 0
        gradcam_sources = []

        for spec in _deep_models:
            batch = np.stack(views, axis=0)
            processed_batch = spec["preprocess"](batch.copy())
            preds = spec["model"].predict(processed_batch, verbose=0)
            avg_preds = np.mean(preds, axis=0)
            top_indices = np.argsort(avg_preds)[::-1][:120]
            decoded = decode_predictions(np.expand_dims(avg_preds, axis=0), top=120)[0]
            overall_synset, overall_name, overall_score = decoded[0]
            overall_name = _canonicalize_breed(overall_name)
            top_is_dog = overall_synset in DOG_SYNSETS

            dog_preds = []
            cat_mass = 0.0
            competitor_mass = 0.0
            object_mass = 0.0
            for class_index, (synset, name, score) in zip(top_indices, decoded):
                if synset in DOG_SYNSETS:
                    dog_preds.append((synset, _canonicalize_breed(name), float(score), int(class_index)))
                elif synset in CAT_SYNSETS:
                    cat_mass += float(score)
                elif _term_signal(name, COMPETING_ANIMAL_TERMS):
                    competitor_mass += float(score)
                elif _term_signal(name, OBJECT_ALERT_TERMS):
                    object_mass += float(score)

            if not dog_preds:
                model_summaries.append({
                    "label": spec["label"],
                    "breed": "No dog detected",
                    "confidence": 0.0,
                    "dog_score": 0.0,
                    "cat_score": round(cat_mass * 100, 1),
                    "competitor_score": round(competitor_mass * 100, 1),
                    "object_score": round(object_mass * 100, 1),
                    "overall_label": overall_name,
                    "overall_confidence": round(float(overall_score) * 100, 1),
                    "top_is_dog": False,
                })
                continue

            dog_mass = sum(score for _, _, score, _ in dog_preds)
            top_synset, top_name, top_score, top_class_index = max(dog_preds, key=lambda item: item[2])
            normalized = [(synset, name, score / dog_mass) for synset, name, score, _ in dog_preds]
            if top_is_dog:
                dog_top_count += 1

            for synset, name, score in normalized:
                ensemble_scores[(synset, name)] += spec["weight"] * score

            model_summaries.append({
                "label": spec["label"],
                "breed": top_name,
                "confidence": round((top_score / dog_mass) * 100, 1),
                "dog_score": round(dog_mass * 100, 1),
                "cat_score": round(cat_mass * 100, 1),
                "competitor_score": round(competitor_mass * 100, 1),
                "object_score": round(object_mass * 100, 1),
                "overall_label": overall_name,
                "overall_confidence": round(float(overall_score) * 100, 1),
                "top_is_dog": top_is_dog,
            })

            heatmap = _compute_gradcam(spec["model"], processed_batch, top_class_index)
            if heatmap is not None:
                gradcam_sources.append((spec["weight"] * max(0.1, dog_mass), heatmap, spec["label"]))

            log.info("[%s] Top: %-30s confidence: %.1f%%", spec["label"], top_name, (top_score / dog_mass) * 100)

        detector_metrics = _evaluate_dog_gate(model_summaries)

        if not ensemble_scores:
            log.info("[Ensemble] No dog detected.")
            return {
                "success": False,
                "error": "No dog detected in the image. Please upload a clearer dog photo with the face or body visible.",
                "svm_result": {
                    "breed": svm_breed,
                    "confidence": svm_conf,
                    "votes": svm_votes,
                    "margin": svm_margin,
                },
                "knn_result": {
                    "breed": knn_breed,
                    "confidence": knn_conf,
                    "votes": knn_votes,
                    "margin": knn_margin,
                },
                "analysis": {
                    "pipeline": "Dedicated dog gate -> HOG -> SVM + k-NN -> MobileNetV2 + EfficientNetB0 ensemble",
                    "confidence_tier": "Rejected - no usable dog signal",
                    "dog_signal": 0,
                    "hog_energy": round(float(np.linalg.norm(hog_feat)) / 25, 2),
                    "hog_texture": round(float(np.std(hog_feat)) * 100, 2),
                    "views_analyzed": len(views),
                    "classical_source": _classical_meta.get("source", "demo-fallback"),
                    "classical_dataset": _classical_meta.get("dataset", "synthetic placeholders"),
                    "classical_samples": _classical_meta.get("samples", len(_X_dummy)),
                    "fine_tuned_source": _fine_tuned_meta.get("source", "standby"),
                    "fine_tuned_status": _fine_tuned_meta.get("status", "not-loaded"),
                    "fine_tuned_primary": fine_tuned_result["primary"] if fine_tuned_result else "Standby",
                    **detector_metrics,
                },
            }

        ensemble_scores = _blend_fine_tuned_scores(ensemble_scores, fine_tuned_result)
        ranked = sorted(ensemble_scores.items(), key=lambda item: item[1], reverse=True)
        total_score = sum(score for _, score in ranked)
        top3 = []
        for (_, breed_name), score in ranked[:3]:
            confidence = round((score / total_score) * 100, 1)
            top3.append({
                "breed": breed_name,
                "confidence": confidence,
                "care_tips": _get_care(breed_name),
            })

        top_breed = top3[0]["breed"]
        top_conf = top3[0]["confidence"]
        agreement = round(
            (
                sum(1 for item in model_summaries if item["breed"] == top_breed)
                / max(1, len([item for item in model_summaries if item["confidence"] > 0]))
            ) * 100,
            1,
        )
        mix_candidates = _build_mix_candidates(top3)
        is_mixed = _is_probable_mix(top3, agreement)
        final_label = top_breed
        final_conf = top_conf
        final_care = top3[0]["care_tips"]
        mix_support = round(top3[0]["confidence"] + (top3[1]["confidence"] if len(top3) > 1 else 0), 1)

        if is_mixed and mix_candidates:
            final_label = mix_candidates[0]["label"]
            final_conf = mix_candidates[0]["confidence"]
            final_care = mix_candidates[0]["care_tips"]

        dog_signal = round(
            sum(item["dog_score"] for item in model_summaries) / max(1, len(model_summaries)),
            1,
        )
        max_dog_signal = round(max(item["dog_score"] for item in model_summaries), 1)
        hog_energy = round(float(np.linalg.norm(hog_feat)) / 25, 2)
        hog_texture = round(float(np.std(hog_feat)) * 100, 2)
        gate_reject = (
            dog_signal < STRICT_DOG_SIGNAL_MIN
            or max_dog_signal < MIN_MODEL_DOG_SIGNAL
            or (dog_top_count == 0 and dog_signal < DOG_SIGNAL_IF_NO_TOP_DOG)
            or (detector_metrics["cat_signal"] >= 8 and detector_metrics["cat_signal"] > dog_signal * 0.45)
            or (detector_metrics["competitor_signal"] >= 16 and detector_metrics["competitor_signal"] > dog_signal * 0.55)
            or (detector_metrics["object_signal"] >= 32 and dog_signal < 55)
        )

        explainability_url = None
        focus_sources = []
        if gradcam_sources:
            combined = np.zeros(TARGET_SIZE, dtype=np.float32)
            total_weight = 0.0
            for weight, heatmap, label in gradcam_sources:
                resized = cv2.resize(heatmap, TARGET_SIZE).astype(np.float32)
                combined += weight * resized
                total_weight += weight
                focus_sources.append({"label": label, "weight": round(weight * 100, 1)})
            if total_weight > 0:
                combined /= total_weight
                explainability_url = _save_explainability_overlay(image_path, views[0], combined)

        if gate_reject:
            log.info(
                "[Gate] Rejected non-dog image. dog_signal=%.1f max_dog_signal=%.1f dog_top_count=%d cat=%.1f competitor=%.1f object=%.1f",
                dog_signal,
                max_dog_signal,
                dog_top_count,
                detector_metrics["cat_signal"],
                detector_metrics["competitor_signal"],
                detector_metrics["object_signal"],
            )
            return {
                "success": False,
                "error": "This image does not appear to contain a dog clearly enough. Please upload a dog photo, not a cat, another animal, or an object.",
                "svm_result": {
                    "breed": svm_breed,
                    "confidence": svm_conf,
                    "votes": svm_votes,
                    "margin": svm_margin,
                },
                "knn_result": {
                    "breed": knn_breed,
                    "confidence": knn_conf,
                    "votes": knn_votes,
                    "margin": knn_margin,
                },
                "deep_models": model_summaries,
                "explainability": {
                    "overlay_url": explainability_url,
                    "summary": "The dedicated dog gate compares dog likelihood against cats, other animals, and object-like signals before breed analysis can proceed.",
                    "focus_sources": focus_sources,
                },
                "analysis": {
                    "pipeline": "Dedicated dog gate -> HOG -> SVM + k-NN -> MobileNetV2 + EfficientNetB0 ensemble",
                    "confidence_tier": "Rejected - not a clear dog",
                    "agreement_score": agreement,
                    "lead_breed": top_breed,
                    "mix_support": mix_support,
                    "dog_signal": dog_signal,
                    "hog_energy": hog_energy,
                    "hog_texture": hog_texture,
                    "views_analyzed": len(views),
                    "classical_source": _classical_meta.get("source", "demo-fallback"),
                    "classical_dataset": _classical_meta.get("dataset", "synthetic placeholders"),
                    "classical_samples": _classical_meta.get("samples", len(_X_dummy)),
                    "fine_tuned_source": _fine_tuned_meta.get("source", "standby"),
                    "fine_tuned_status": _fine_tuned_meta.get("status", "not-loaded"),
                    "fine_tuned_primary": fine_tuned_result["primary"] if fine_tuned_result else "Standby",
                    **detector_metrics,
                },
            }

        log.info("[Ensemble] Final answer: %s (lead=%s | SVM=%s, kNN=%s)", final_label, top_breed, svm_breed, knn_breed)

        return {
            "success": True,
            "top_breed": final_label,
            "lead_breed": top_breed,
            "confidence": final_conf,
            "top3": top3,
            "is_mixed": is_mixed,
            "mix_candidates": mix_candidates,
            "care_tips": final_care,
            "svm_result": {
                "breed": svm_breed,
                "confidence": svm_conf,
                "votes": svm_votes,
                "margin": svm_margin,
            },
            "knn_result": {
                "breed": knn_breed,
                "confidence": knn_conf,
                "votes": knn_votes,
                "margin": knn_margin,
            },
            "deep_models": model_summaries,
            "explainability": {
                "overlay_url": explainability_url,
                "summary": "Bright zones show the image regions that contributed most to the ensemble's top dog decision.",
                "focus_sources": focus_sources,
            },
            "analysis": {
                "pipeline": "Dedicated dog gate -> HOG -> SVM + k-NN -> MobileNetV2 + EfficientNetB0 ensemble",
                "confidence_tier": "Possible mix profile" if is_mixed else _confidence_tier(top_conf),
                "agreement_score": agreement,
                "lead_breed": top_breed,
                "mix_support": mix_support,
                "dog_signal": dog_signal,
                "hog_energy": hog_energy,
                "hog_texture": hog_texture,
                "views_analyzed": len(views),
                "classical_source": _classical_meta.get("source", "demo-fallback"),
                "classical_dataset": _classical_meta.get("dataset", "synthetic placeholders"),
                "classical_samples": _classical_meta.get("samples", len(_X_dummy)),
                "fine_tuned_source": _fine_tuned_meta.get("source", "standby"),
                "fine_tuned_status": _fine_tuned_meta.get("status", "not-loaded"),
                "fine_tuned_primary": fine_tuned_result["primary"] if fine_tuned_result else "Standby",
                **detector_metrics,
            },
        }

    except Exception as exc:
        log.exception("Prediction error: %s", exc)
        return {"success": False, "error": f"Prediction error: {exc}"}
