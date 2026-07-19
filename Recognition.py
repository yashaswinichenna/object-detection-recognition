"""
Recognition.py
--------------
Secondary recognition stage using Inception v3 (transfer learning), as
described in the project report's System Architecture:

    Camera -> SSD/YOLO (Detection) -> per-class Inception v3 (Recognition)

Two separate fine-tuned Inception v3 models are loaded on demand:
    - a "person" model  -> recognizes specific known faces
    - a "currency" model -> recognizes currency note denominations

If a detected object's class label matches "person" or "currency" style
classes, the corresponding cropped region is passed through the matching
Inception v3 model to get a fine-grained label. This keeps the framework
scalable/adaptable, as noted in the abstract.

Model files are NOT included in this repo (see README "Model Weights"
section) — plug in your own trained .h5 models under model/recognition/.
"""

import os
import numpy as np
import cv2 as cv

try:
    from tensorflow.keras.applications.inception_v3 import preprocess_input
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

FACE_MODEL_PATH = os.path.join("model", "recognition", "face_inception_v3.h5")
CURRENCY_MODEL_PATH = os.path.join("model", "recognition", "currency_inception_v3.h5")

FACE_LABELS_PATH = os.path.join("model", "recognition", "face_labels.txt")
CURRENCY_LABELS_PATH = os.path.join("model", "recognition", "currency_labels.txt")

INCEPTION_INPUT_SIZE = (299, 299)

_face_model = None
_currency_model = None
_face_labels = None
_currency_labels = None


def _load_labels(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def load_recognition_models():
    """
    Lazily loads the face and currency Inception v3 models if the weight
    files and TensorFlow are available. Safe to call even if the models
    aren't present (recognition will simply be skipped).
    """
    global _face_model, _currency_model, _face_labels, _currency_labels

    if not TF_AVAILABLE:
        print("[Recognition] TensorFlow not installed - recognition stage disabled.")
        return

    if os.path.exists(FACE_MODEL_PATH):
        _face_model = load_model(FACE_MODEL_PATH)
        _face_labels = _load_labels(FACE_LABELS_PATH)
        print("[Recognition] Face Inception v3 model loaded.")
    else:
        print(f"[Recognition] No face model found at {FACE_MODEL_PATH} - skipping.")

    if os.path.exists(CURRENCY_MODEL_PATH):
        _currency_model = load_model(CURRENCY_MODEL_PATH)
        _currency_labels = _load_labels(CURRENCY_LABELS_PATH)
        print("[Recognition] Currency Inception v3 model loaded.")
    else:
        print(f"[Recognition] No currency model found at {CURRENCY_MODEL_PATH} - skipping.")


def _prepare_crop(image, box):
    x, y, w, h = box
    x, y = max(x, 0), max(y, 0)
    crop = image[y:y + h, x:x + w]
    if crop.size == 0:
        return None
    crop = cv.resize(crop, INCEPTION_INPUT_SIZE)
    crop = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
    crop = np.expand_dims(crop.astype("float32"), axis=0)
    return preprocess_input(crop)


def recognize_face(image, box):
    """Runs the face Inception v3 model on a cropped 'person' detection."""
    if _face_model is None:
        return None
    crop = _prepare_crop(image, box)
    if crop is None:
        return None
    preds = _face_model.predict(crop, verbose=0)
    idx = int(np.argmax(preds[0]))
    label = _face_labels[idx] if _face_labels and idx < len(_face_labels) else f"person_class_{idx}"
    return label, float(preds[0][idx])


def recognize_currency(image, box):
    """Runs the currency Inception v3 model on a cropped 'currency' detection."""
    if _currency_model is None:
        return None
    crop = _prepare_crop(image, box)
    if crop is None:
        return None
    preds = _currency_model.predict(crop, verbose=0)
    idx = int(np.argmax(preds[0]))
    label = _currency_labels[idx] if _currency_labels and idx < len(_currency_labels) else f"currency_class_{idx}"
    return label, float(preds[0][idx])


def recognize(image, box, class_label):
    """
    Dispatches to the correct recognizer based on the detector's class
    label. Returns a (label, confidence) tuple, or None if no matching
    recognition model is available/loaded.
    """
    label_lower = class_label.lower()
    if label_lower == "person":
        return recognize_face(image, box)
    if label_lower == "currency":
        return recognize_currency(image, box)
    return None
