# YOLO Object Detection

Simple object detection using YOLOv8. Detects common objects in images with confidence scores.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python proj12.py
```

Place your image as `dog.jpg` or edit `IMAGE_PATH` in the script.

## Example Output
```
Found 1 objects:
  • dog: 94.84% confidence
```

Saves annotated image to `detected_objects.jpg`.

## What it detects
80+ common objects: people, animals, vehicles, furniture, sports equipment, etc.