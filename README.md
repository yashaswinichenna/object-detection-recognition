# Object Detection and Recognition for the Visually Impaired

A framework that helps visually impaired users understand their surroundings
by detecting objects (people, everyday items, currency, etc.) through a
camera feed, optionally recognizing fine-grained details (whose face, which
currency note), and speaking the results aloud.

> Project by Dept. of Computer Science and Engineering (AI & ML),
> Kommuri Pratap Reddy Institute of Technology.

## How it works

```
Camera / Image / Video
        |
        v
   YOLOv3 Detector   <-- Detection stage (bounding boxes + object class)
        |
        v
 Inception v3 Models <-- Recognition stage (face ID / currency denomination)
        |
        v
   gTTS + playsound  <-- Spoken audio feedback
```

This mirrors the two-stage pipeline in the accompanying project report:
a Single-Shot style detector (here, YOLOv3) proposes objects and coarse
classes, and separate fine-tuned Inception v3 models recognize specific
faces or currency notes when those classes are detected. Results are
converted to speech so a visually impaired user gets audio feedback about
their surroundings.

## Features

- Real-time detection from a webcam, a video file, or a single image
- Spoken (text-to-speech) announcements of detected objects, run on a
  background thread so audio doesn't block the video feed
- Pluggable recognition stage: drop in your own trained face/currency
  Inception v3 models to get fine-grained recognition
- Clean separation of concerns: detection, recognition, and audio feedback
  each live in their own module

## Project structure

```
object-detection-recognition/
├── src/
│   ├── main.py              # Entry point / CLI
│   ├── ObjectDetection.py   # YOLOv3 detection + drawing boxes
│   ├── Recognition.py       # Inception v3 face/currency recognition
│   └── AudioFeedback.py     # gTTS + playsound, threaded
├── model/
│   ├── yolov3.cfg           # (downloaded) YOLOv3 network config
│   ├── yolov3.weights       # (downloaded) YOLOv3 pretrained weights
│   ├── yolov3.labels        # (downloaded) class names
│   └── recognition/         # put your own fine-tuned .h5 models here
├── play/                    # scratch folder for generated speech .mp3 files
├── docs/                    # original project report / diagrams
├── download_model.sh        # fetches YOLOv3 weights/config/labels
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd object-detection-recognition
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the detector weights

Model weight files are too large to store in git, so fetch them separately:

```bash
bash download_model.sh
```

This downloads `model/yolov3.cfg`, `model/yolov3.weights`, and
`model/yolov3.labels` (COCO's 80 classes).

> **Note on the "currency" class:** the project report trains its SSD
> detector on a *modified* PASCAL VOC 2007 dataset with an added currency
> class. Stock YOLOv3/COCO weights do not include a currency class. To
> reproduce that part of the report, fine-tune the detector on your own
> currency-augmented dataset and swap in the resulting weights/labels file.

### 3. (Optional) Add recognition models

To enable face or currency **recognition** (not just detection), place your
own fine-tuned Inception v3 Keras models here:

```
model/recognition/face_inception_v3.h5
model/recognition/face_labels.txt
model/recognition/currency_inception_v3.h5
model/recognition/currency_labels.txt
```

Each `*_labels.txt` should have one class name per line, in the same order
the model was trained on. If these files aren't present, detection still
works — recognition is simply skipped for that class.

### 4. Run it

```bash
# Live webcam
python src/main.py --mode webcam

# Single image
python src/main.py --mode image --path path/to/photo.jpg

# Video file
python src/main.py --mode video --path path/to/clip.mp4
```

Press `q` to quit a webcam/video window.

## Requirements

- Python 3.7+
- A working webcam (for `--mode webcam`)
- Internet connection (gTTS calls Google's TTS API; also needed for
  `download_model.sh`)

See `requirements.txt` for exact packages
(`numpy`, `opencv-python`, `gTTS`, `playsound`, `tensorflow`).

## Roadmap / future work

As noted in the project report's conclusion, planned future work includes
making face and currency recognition spoof-proof (e.g. liveness detection)
to prevent the system from being fooled by photos or printed images.

## License

MIT — see [LICENSE](LICENSE).
