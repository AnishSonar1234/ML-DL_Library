# ML & DL Library

A unified repository for Machine Learning and Deep Learning projects, pretrained/custom model pipelines, and interactive web/desktop inference applications.

## Directory Structure

```text
ML/
├── README.md                  # Repository overview and model summary (this file)
├── .gitignore                 # Root Python, virtual environment, and OS ignore rules
├── Face_Detection/            # Real-time 7-person face detection & recognition (YuNet + SFace)
│   ├── README.md              # Detailed model & pipeline documentation
│   ├── app.py                 # Desktop OpenCV webcam / image recognition app
│   ├── web_app.py             # Flask web application & REST API
│   ├── models/                # ONNX models (YuNet detector & SFace recognizer)
│   ├── faces/                 # Reference face folders (1 folder per person, up to 7)
│   ├── static/ & templates/   # Web frontend (HTML/CSS/JS)
│   ├── requirements.txt       # Python dependencies
│   └── render.yaml            # Render deployment configuration
└── ObjectDetection/           # Real-time object detection & instance segmentation (Mask R-CNN)
    ├── README.md              # Detailed model & architecture documentation
    ├── app.py                 # Flask web application & REST API
    ├── live_detect.py         # Multi-threaded OpenCV webcam / video detector
    ├── templates/             # Web frontend (HTML5 canvas overlay)
    └── .gitignore             # Ignores venv/, __pycache__/, and *.pth weights
```

## Model Summary

| Project | Task | Model / Architecture | Framework / Format | Entry Points | Details |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Face_Detection** | Face Detection & Identity Recognition (up to 7 people) | **YuNet** (`face_detection_yunet_2023mar`) + **SFace** (`face_recognition_sface_2021dec`) with Cosine Similarity | OpenCV Zoo (ONNX) + Flask | `web_app.py`, `app.py` | [Face_Detection/README.md](Face_Detection/README.md) |
| **ObjectDetection** | Object Detection & Instance Segmentation (COCO classes) | **Mask R-CNN ResNet-50 FPN v2** (`maskrcnn_resnet50_fpn_v2`) | PyTorch / TorchVision (`.pth`) + Flask | `app.py`, `live_detect.py` | [ObjectDetection/README.md](ObjectDetection/README.md) |

## Quick Start

1. Clone the repository:
   ```bash
   git clone https://github.com/AnishSonar1234/ML-DL_Library.git
   cd ML-DL_Library
   ```
2. Navigate to the project folder you want to run and follow the setup instructions in its `README.md`:
   - [Face Detection & Recognition](Face_Detection/README.md)
   - [Object Detection & Instance Segmentation](ObjectDetection/README.md)
