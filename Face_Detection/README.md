# 7-Face Webcam Detector

A simple, lightweight webcam application that detects and recognizes **up to 7 people** using OpenCV's built-in **YuNet** (face detector) and **SFace** (face recognizer).

## Folder Structure

```
Phaltu/
├── app.py               # Main webcam face recognition app
├── requirements.txt     # Python dependencies (opencv-python, numpy)
├── faces/               # Put photos of your 7 people here (1 folder per person)
│   ├── person_1/
│   ├── person_2/
│   ├── ...
│   └── person_7/
├── models/              # Auto-downloaded ONNX models (YuNet & SFace)
└── snapshots/           # Saved webcam snapshots (press 'S')
```

## How to Add Your 7 People

1. Open the `faces/` folder.
2. Rename `person_1` through `person_7` to each person's name (e.g. `Ankush`, `Rahul`, etc.).
3. Drop **1 to 5 clear, front-facing photos** (`.jpg`, `.png`, `.webp`) into each person's folder.

## How to Run

### Option 1: Web Application (Recommended)
```powershell
python web_app.py
```
Then open **http://127.0.0.1:5000** in your browser, click **Start Camera**, and upload or capture your 7 people directly in the UI.

### Option 2: Desktop OpenCV Window
```powershell
python app.py
```

### Optional Flags
- Use a different webcam: `python app.py --camera 1`
- Test on a single photo: `python app.py --image path/to/photo.jpg`
- Adjust matching strictness: `python app.py --threshold 0.42`

## Controls (While Camera Is Open)

- **Q** or **Esc**: Quit
- **R**: Reload `faces/` folder (after adding or changing photos)
- **S**: Save a snapshot to `snapshots/`
- **+** / **-**: Increase or decrease recognition threshold live
