"""
main.py
-------
Object Detection and Recognition Framework for the Visually Impaired.

Pipeline (per project report):
    Camera / Image / Video  --> SSD/YOLO detector (Detection)
                             --> Inception v3 models (Recognition: faces, currency)
                             --> gTTS audio feedback (spoken output)

Usage:
    python main.py --mode webcam
    python main.py --mode image --path path/to/image.jpg
    python main.py --mode video --path path/to/video.mp4

Press 'q' to quit the webcam/video window.
"""

import argparse
import sys

import cv2 as cv
import numpy as np

from ObjectDetection import detectObject, displayImage
from AudioFeedback import speak, delete_play_directory
import Recognition

MODEL_DIR = "model"
LABELS_PATH = f"{MODEL_DIR}/yolov3.labels"
CONFIG_PATH = f"{MODEL_DIR}/yolov3.cfg"
WEIGHTS_PATH = f"{MODEL_DIR}/yolov3.weights"

class_labels = None
cnn_model = None
cnn_layer_names = None
playcount = 0


def load_libraries():
    """Loads the YOLOv3 model, its config/weights, and class labels."""
    global class_labels, cnn_model, cnn_layer_names

    try:
        class_labels = open(LABELS_PATH).read().strip().split("\n")
    except FileNotFoundError:
        print(f"ERROR: Labels file not found at {LABELS_PATH}")
        print("See README.md > 'Model Weights' for download instructions.")
        sys.exit(1)

    try:
        cnn_model = cv.dnn.readNetFromDarknet(CONFIG_PATH, WEIGHTS_PATH)
    except cv.error:
        print(f"ERROR: Could not load YOLOv3 config/weights from {MODEL_DIR}/")
        print("See README.md > 'Model Weights' for download instructions.")
        sys.exit(1)

    layer_names = cnn_model.getLayerNames()
    out_layers = cnn_model.getUnconnectedOutLayers()
    # Works whether getUnconnectedOutLayers() returns a flat array (newer
    # OpenCV) or an array of single-element arrays (older OpenCV).
    if hasattr(out_layers[0], "__len__"):
        cnn_layer_names = [layer_names[i[0] - 1] for i in out_layers]
    else:
        cnn_layer_names = [layer_names[i - 1] for i in out_layers]

    Recognition.load_recognition_models()


def _announce(detected_cls, image, boxes, class_ids):
    """Builds a spoken sentence from detections (+ recognition, if available)."""
    global playcount
    if not detected_cls:
        return

    phrases = []
    for i, label in enumerate(detected_cls):
        phrase = label
        result = Recognition.recognize(image, boxes[i], label)
        if result is not None:
            fine_label, confidence = result
            phrase = f"{label} recognized as {fine_label}"
        phrases.append(phrase)

    sentence = "Detected: " + ", ".join(phrases)
    print(sentence)
    speak(sentence, playcount)
    playcount += 1


def detect_from_image(image_path):
    label_colors = np.random.randint(0, 255, size=(len(class_labels), 3), dtype="uint8")

    image = cv.imread(image_path)
    if image is None:
        print(f"ERROR: Invalid image path: {image_path}")
        sys.exit(1)

    image_height, image_width = image.shape[:2]
    image, detected_cls, boxes, confidences, class_ids = detectObject(
        cnn_model, cnn_layer_names, image_height, image_width,
        image, label_colors, class_labels
    )

    _announce(detected_cls, image, boxes, class_ids)
    displayImage(image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def _detect_from_stream(video_source):
    label_colors = np.random.randint(0, 255, size=(len(class_labels), 3), dtype="uint8")

    video = cv.VideoCapture(video_source)
    if not video.isOpened():
        print(f"ERROR: Unable to open video source: {video_source}")
        sys.exit(1)

    frame_height, frame_width = None, None

    while True:
        grabbed, frame = video.read()
        if not grabbed:
            break

        if frame_width is None or frame_height is None:
            frame_height, frame_width = frame.shape[:2]

        frame, detected_cls, boxes, confidences, class_ids = detectObject(
            cnn_model, cnn_layer_names, frame_height, frame_width,
            frame, label_colors, class_labels
        )

        _announce(detected_cls, frame, boxes, class_ids)
        displayImage(frame)

        if cv.waitKey(5) & 0xFF == ord("q"):
            break

    video.release()
    cv.destroyAllWindows()


def detect_from_video(video_path):
    _detect_from_stream(video_path)


def detect_from_webcam():
    _detect_from_stream(0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Object Detection and Recognition for the Visually Impaired"
    )
    parser.add_argument(
        "--mode", choices=["webcam", "image", "video"], default="webcam",
        help="Input source: live webcam, a single image, or a video file."
    )
    parser.add_argument(
        "--path", type=str, default=None,
        help="Path to the image/video file (required for --mode image/video)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    load_libraries()
    delete_play_directory()

    if args.mode == "webcam":
        detect_from_webcam()
    elif args.mode == "image":
        if not args.path:
            print("ERROR: --path is required when --mode is 'image'")
            sys.exit(1)
        detect_from_image(args.path)
    elif args.mode == "video":
        if not args.path:
            print("ERROR: --path is required when --mode is 'video'")
            sys.exit(1)
        detect_from_video(args.path)
