# Object Detection & Instance Segmentation (Mask R-CNN)

A PyTorch / TorchVision object detection and instance segmentation project powered by **Mask R-CNN ResNet-50 FPN v2** (`maskrcnn_resnet50_fpn_v2`) trained on COCO categories, featuring both a **Flask web app** and a **multi-threaded OpenCV live detector**.

## Model Architecture & Details

- **Model:** `maskrcnn_resnet50_fpn_v2` (from `torchvision.models.detection`)
- **Weights:** `maskrcnn_coco_final_weights.pth` (loaded with `weights_only=True`)
- **Categories:** COCO class labels (`MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]`)

### Two-Stage Architecture
1. **Backbone + Feature Pyramid Network (FPN v2):**
   - **ResNet-50** extracts hierarchical visual features, and **FPN v2** builds multi-scale feature maps so objects of varying sizes are detected accurately.
2. **Stage 1 — Region Proposal Network (RPN):**
   - Slides over FPN feature maps to propose candidate bounding boxes (Regions of Interest / RoIs).
3. **Stage 2 — RoI Heads (Detection + Segmentation):**
   - **Box Head:** Uses RoIAlign to classify each proposal into COCO categories and refine bounding box coordinates.
   - **Mask Head (`mask_roi_pool`, `mask_head`, `mask_predictor`):** Predicts a pixel-level binary segmentation mask for each detected instance (`mask > 0.5`).

### Inference & Performance Optimizations
- **Dynamic Mask Branch Toggling:**
  - When instance masks are disabled (`masks=false` in `app.py` or `USE_MASKS = False` in `live_detect.py`), `roi_heads.mask_roi_pool`, `mask_head`, and `mask_predictor` are set to `None` to bypass mask head computation for significantly faster inference.
- **Adaptive Input Scaling:**
  - **CUDA GPU:** `min_size = (480,)`, `max_size = 640` with `torch.amp.autocast("cuda", dtype=torch.float16)` and `torch.backends.cudnn.benchmark = True`.
  - **CPU:** `min_size = (320,)`, `max_size = 480`.
- **Thread-Safe & Asynchronous Execution:**
  - `app.py` protects model inference with `threading.Lock()` and `torch.inference_mode()`, and converts binary masks into simplified polygon contours (`cv2.findContours` + `cv2.approxPolyDP`) for lightweight HTML5 canvas rendering.
  - `live_detect.py` uses `LatestFrameCapture` (background frame reader with `CAP_DSHOW` + `MJPG` + `BUFFERSIZE=1` on Windows) and a separate `detector_worker` thread so the live display loop never stalls waiting for inference.

## Folder Structure

```text
ObjectDetection/
├── app.py                           # Flask web server & /api/detect endpoint
├── live_detect.py                   # Multi-threaded OpenCV webcam / video detector
├── templates/index.html             # Web UI with canvas box & polygon mask overlay
├── maskrcnn_coco_final_weights.pth  # Model weights (gitignored via *.pth)
└── .gitignore                       # Ignores venv/, __pycache__/, *.pyc, *.pth
```

> **Note on Weights:** `maskrcnn_coco_final_weights.pth` (~185 MB) is excluded from Git via `.gitignore` (`*.pth`) because it exceeds GitHub's 100 MB file size limit. Ensure `maskrcnn_coco_final_weights.pth` is present inside `ObjectDetection/` before running.

## Setup & Installation

```powershell
cd ObjectDetection
pip install torch torchvision opencv-python numpy flask
```

## How to Run

### Option 1: Flask Web Application
```powershell
python app.py
```
Open **http://127.0.0.1:5000** in your browser. Default confidence threshold is `0.6` (`DEFAULT_THRESH = 0.6`), with a toggle for bounding-box-only vs. instance segmentation masks.

### Option 2: Live OpenCV Webcam / Video Detector
```powershell
python live_detect.py
```
Key configuration constants at the top of `live_detect.py`:
- `SCORE_THRESH = 0.95`: Minimum confidence score to display detections.
- `USE_MASKS = False`: Set to `True` to enable pixel masks (recommended with CUDA GPU).
- `CAMERA_INDEX = 0`: Webcam index or path to a video file (e.g. `"video.mp4"`).

## Web API Endpoints (`app.py`)

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the web UI (`templates/index.html`) |
| `/api/detect` | `POST` | Accepts `image` file, `threshold` (`0.05`–`0.99`), and `masks` (`true`/`false`); returns JSON detections (`label`, `score`, `box`, `color`, optional `polygons`) and `inference_ms` |
