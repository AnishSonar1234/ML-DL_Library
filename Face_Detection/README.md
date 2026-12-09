# Face Detection & Recognition (YuNet + SFace)

A lightweight real-time face detection and recognition application (web UI + desktop OpenCV) that identifies **up to 7 people** (`MAX_PEOPLE = 7`) using OpenCV Zoo's **YuNet** detector and **SFace** recognizer.

## Model Architecture & Pipeline

The recognition pipeline runs in three sequential stages:

1. **Stage 1 — Face Detection (`YuNet`)**
   - **Model:** `face_detection_yunet_2023mar.onnx` (via `cv2.FaceDetectorYN`)
   - **Role:** Anchor-free, lightweight CNN face detector that localizes faces and predicts 5 facial landmarks per face (right eye, left eye, nose tip, right mouth corner, left mouth corner).
   - **Configuration (`app.py`):**
     - `score_threshold = 0.8`
     - `nms_threshold = 0.3`
     - `top_k = 5000`
     - Dynamic input resolution synced per frame via `detector.setInputSize((width, height))`

2. **Stage 2 — Face Alignment & Feature Extraction (`SFace`)**
   - **Model:** `face_recognition_sface_2021dec.onnx` (via `cv2.FaceRecognizerSF`)
   - **Role:**
     1. **Alignment (`alignCrop`):** Uses the 5 YuNet landmarks to warp and crop the detected face into a canonical pose.
     2. **Embedding (`feature`):** Extracts a discriminative deep face embedding vector for the aligned face.

3. **Stage 3 — Identity Matching (Cosine Similarity)**
   - **Metric:** `cv2.FaceRecognizerSF_FR_COSINE`
   - **Logic:** Each detected face embedding is compared against all stored reference embeddings in `faces/<person_name>/`.
   - **Threshold:** `DEFAULT_THRESHOLD = 0.38` (OpenCV's recommended SFace cosine threshold is ~`0.363`). Predictions below the threshold are labeled `Unknown`; otherwise the highest-scoring person is returned with a 0–100% confidence score.
   - **Auto-Download:** `ensure_models()` automatically downloads both ONNX models from `opencv/opencv_zoo` into `models/` if missing.

## Folder Structure

```text
Face_Detection/
├── app.py                   # Core YuNet+SFace pipeline & desktop OpenCV app
├── web_app.py               # Flask web server & REST API (thread-safe model lock)
├── faces/                   # Reference photos (1 subfolder per person, max 7 folders)
├── models/                  # ONNX weights (YuNet & SFace)
├── snapshots/               # Saved desktop snapshots (gitignored)
├── static/                  # Web frontend JS & CSS
├── templates/index.html     # Web UI template
├── requirements.txt         # Python dependencies
├── requirements-web.txt     # Web deployment dependencies (Flask + gunicorn)
└── render.yaml              # Render web service configuration
```

## Setup & Installation

```powershell
cd Face_Detection
pip install -r requirements.txt
```

## How to Run

### Option 1: Web Application (Recommended)
```powershell
python web_app.py
```
Open **http://127.0.0.1:5000** in your browser to start the webcam, adjust the recognition threshold (`0.15`–`0.85`), and upload/manage up to 7 people.

### Option 2: Desktop OpenCV Window
```powershell
python app.py
```

**Optional CLI Flags (`app.py`):**
- Select camera index: `python app.py --camera 1`
- Run on a static image: `python app.py --image path/to/photo.jpg`
- Set initial cosine threshold: `python app.py --threshold 0.42`

**Desktop Controls:**
- `Q` / `Esc`: Quit
- `R`: Reload reference faces from `faces/`
- `S`: Save a snapshot to `snapshots/`
- `+` / `-`: Adjust recognition threshold live

## Web API Endpoints (`web_app.py`)

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the web UI (`templates/index.html`) |
| `/api/people` | `GET` | Lists loaded people and reference photo counts |
| `/api/people` | `POST` | Uploads photos (`name`, `photos`) and reloads embeddings |
| `/api/people/<name>` | `DELETE` | Deletes a person's folder and reloads embeddings |
| `/api/reload` | `POST` | Reloads all reference faces from `faces/` |
| `/api/recognize` | `POST` | Runs YuNet + SFace on a single uploaded `frame` with `threshold` |
