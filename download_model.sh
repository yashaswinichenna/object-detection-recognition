#!/usr/bin/env bash
# Downloads the YOLOv3 config, weights, and COCO class labels needed by
# main.py. These files are too large to commit to git, so they're fetched
# here instead.
#
# Usage: bash download_model.sh

set -e

mkdir -p model

echo "Downloading YOLOv3 config..."
curl -L -o model/yolov3.cfg https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg

echo "Downloading YOLOv3 weights (about 236 MB, this may take a while)..."
curl -L -o model/yolov3.weights https://pjreddie.com/media/files/yolov3.weights

echo "Downloading COCO class labels..."
curl -L -o model/yolov3.labels https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names

echo ""
echo "Done. model/yolov3.cfg, model/yolov3.weights, and model/yolov3.labels are ready."
echo ""
echo "NOTE: The default COCO labels do NOT include a 'currency' class."
echo "To match the project report (which adds a currency class to a"
echo "modified PASCAL VOC 2007 dataset), you'll need to retrain/fine-tune"
echo "the detector on your own currency-augmented dataset and replace"
echo "model/yolov3.weights + model/yolov3.labels accordingly."
