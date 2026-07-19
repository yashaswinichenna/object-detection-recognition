"""
ObjectDetection.py
------------------
Core detection utilities used by main.py.

Implements:
    detectObject(...)  -> runs a forward pass of the CNN (YOLOv3) on a frame,
                           draws bounding boxes + labels, and returns the
                           annotated frame along with detected class names,
                           boxes, confidences and class ids.
    displayImage(...)  -> shows the annotated frame in an OpenCV window.

This mirrors the "SSD / detection -> Inception v3 / recognition" pipeline
described in the project report: a detector proposes object regions and
class labels (e.g. person, currency), and (optionally) a secondary
recognition model can be run on the cropped region for fine-grained
recognition (e.g. whose face, which currency note).
"""

import cv2 as cv
import numpy as np

CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
INPUT_WIDTH = 416
INPUT_HEIGHT = 416


def detectObject(cnn_model, cnn_layer_names, image_height, image_width,
                  image, label_colors, class_labels):
    """
    Runs object detection on a single image/frame.

    Returns:
        image        : annotated image (bounding boxes + labels drawn)
        detected_cls : list of class-name strings detected in this frame
        boxes        : list of [x, y, w, h] boxes (post-NMS)
        confidences  : list of confidence scores (post-NMS)
        class_ids    : list of class ids (post-NMS)
    """
    blob = cv.dnn.blobFromImage(image, 1 / 255.0, (INPUT_WIDTH, INPUT_HEIGHT),
                                 swapRB=True, crop=False)
    cnn_model.setInput(blob)
    layer_outputs = cnn_model.forward(cnn_layer_names)

    boxes = []
    confidences = []
    class_ids = []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]

            if confidence > CONFIDENCE_THRESHOLD:
                box = detection[0:4] * np.array(
                    [image_width, image_height, image_width, image_height])
                (center_x, center_y, width, height) = box.astype("int")

                x = int(center_x - (width / 2))
                y = int(center_y - (height / 2))

                boxes.append([x, y, int(width), int(height)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    idxs = cv.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

    detected_cls = []
    final_boxes = []
    final_confidences = []
    final_class_ids = []

    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])

            color = [int(c) for c in label_colors[class_ids[i]]]
            cv.rectangle(image, (x, y), (x + w, y + h), color, 2)

            label = class_labels[class_ids[i]]
            text = f"{label}: {confidences[i]:.2f}"
            cv.putText(image, text, (x, max(y - 5, 0)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detected_cls.append(label)
            final_boxes.append(boxes[i])
            final_confidences.append(confidences[i])
            final_class_ids.append(class_ids[i])

    return image, detected_cls, final_boxes, final_confidences, final_class_ids


def displayImage(image, window_name="Detected Objects"):
    """Displays the annotated image in a window."""
    cv.imshow(window_name, image)
    cv.waitKey(1)
