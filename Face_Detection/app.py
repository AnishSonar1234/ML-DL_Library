"""Simple 7-Face Webcam Recognition App using OpenCV YuNet + SFace."""

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "faces"
MODELS_DIR = BASE_DIR / "models"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"

MAX_PEOPLE = 7
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_THRESHOLD = 0.38  # OpenCV SFace recommended cosine threshold is ~0.363

MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def ensure_models() -> tuple[Path, Path]:
    """Download YuNet and SFace ONNX models if they are not present locally."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODEL_URLS.items():
        dest = MODELS_DIR / filename
        if not dest.exists():
            print(f"[Setup] Downloading {filename}...")
            urllib.request.urlretrieve(url, dest)
            print(f"[Setup] Saved to {dest}")
    return (
        MODELS_DIR / "face_detection_yunet_2023mar.onnx",
        MODELS_DIR / "face_recognition_sface_2021dec.onnx",
    )


def create_models(
    detector_path: Path, recognizer_path: Path
) -> tuple[cv2.FaceDetectorYN, cv2.FaceRecognizerSF]:
    """Initialize OpenCV YuNet detector and SFace recognizer."""
    detector = cv2.FaceDetectorYN.create(
        model=str(detector_path),
        config="",
        input_size=(320, 320),
        score_threshold=0.8,
        nms_threshold=0.3,
        top_k=5000,
    )
    recognizer = cv2.FaceRecognizerSF.create(
        model=str(recognizer_path),
        config="",
    )
    return detector, recognizer


def detect_faces(detector: cv2.FaceDetectorYN, image: np.ndarray) -> np.ndarray:
    """Detect faces in a BGR image after syncing the detector input size."""
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def load_known_faces(
    detector: cv2.FaceDetectorYN, recognizer: cv2.FaceRecognizerSF
) -> dict[str, list[np.ndarray]]:
    """Load reference face embeddings for up to MAX_PEOPLE folders in faces/."""
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    known: dict[str, list[np.ndarray]] = {}

    person_dirs = sorted(p for p in FACES_DIR.iterdir() if p.is_dir())[:MAX_PEOPLE]
    for person_dir in person_dirs:
        embeddings: list[np.ndarray] = []
        image_files = sorted(
            f for f in person_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[Warning] Could not read image: {img_path}")
                continue
            faces = detect_faces(detector, img)
            if len(faces) == 0:
                print(f"[Warning] No face found in: {img_path}")
                continue
            # Pick the largest detected face in the reference photo.
            largest_face = max(faces, key=lambda f: float(f[2] * f[3]))
            aligned = recognizer.alignCrop(img, largest_face)
            feature = recognizer.feature(aligned)
            embeddings.append(feature)

        if embeddings:
            known[person_dir.name] = embeddings
            print(f"[Loaded] {person_dir.name}: {len(embeddings)} photo(s)")

    if not known:
        print(
            "[Info] No reference faces loaded yet. "
            f"Add photos inside {FACES_DIR}\\<person_name>\\ and press 'R' to reload."
        )
    return known


def match_face(
    recognizer: cv2.FaceRecognizerSF,
    feature: np.ndarray,
    known_faces: dict[str, list[np.ndarray]],
    threshold: float,
) -> tuple[str, float]:
    """Return the best matching person name (or 'Unknown') and cosine score."""
    best_name = "Unknown"
    best_score = -1.0

    for name, ref_embeddings in known_faces.items():
        for ref_feat in ref_embeddings:
            score = float(
                recognizer.match(feature, ref_feat, cv2.FaceRecognizerSF_FR_COSINE)
            )
            if score > best_score:
                best_score = score
                best_name = name

    if best_score < threshold:
        return "Unknown", max(best_score, 0.0)
    return best_name, best_score


def score_to_percent(score: float) -> int:
    """Map cosine similarity roughly into a readable 0-100% confidence."""
    return int(np.clip(score * 100.0, 0, 100))


def draw_face_box(
    frame: np.ndarray,
    face: np.ndarray,
    name: str,
    score: float,
) -> None:
    """Draw a bounding box and label for one detected face."""
    x, y, w, h = face[:4].astype(int)
    is_known = name != "Unknown"
    color = (46, 204, 113) if is_known else (60, 76, 231)  # Green vs Red (BGR)

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{name} ({score_to_percent(score)}%)" if is_known else "Unknown"
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
    )
    label_y = max(y - 8, text_h + 10)
    cv2.rectangle(
        frame,
        (x, label_y - text_h - 8),
        (x + text_w + 12, label_y + baseline - 2),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        label,
        (x + 6, label_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    known_count: int,
    detected_names: list[str],
    threshold: float,
) -> None:
    """Draw a lightweight status bar at the top of the frame."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 58), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    status = (
        f"People loaded: {known_count}/{MAX_PEOPLE}  |  "
        f"Threshold: {threshold:.2f}  |  FPS: {fps:.1f}"
    )
    cv2.putText(
        frame,
        status,
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    if known_count == 0:
        hint = "Add photos to faces/<name>/ then press 'R' to reload | Q: Quit"
    elif detected_names:
        hint = f"In frame: {', '.join(detected_names)} | R: Reload | S: Snapshot | Q: Quit"
    else:
        hint = "No known face in frame | R: Reload | +/-: Threshold | S: Snapshot | Q: Quit"

    cv2.putText(
        frame,
        hint,
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 230, 255),
        1,
        cv2.LINE_AA,
    )


def recognize_faces(
    frame: np.ndarray,
    detector: cv2.FaceDetectorYN,
    recognizer: cv2.FaceRecognizerSF,
    known_faces: dict[str, list[np.ndarray]],
    threshold: float,
) -> list[dict]:
    """Detect and recognize all faces in a BGR frame, returning structured results."""
    faces = detect_faces(detector, frame)
    results: list[dict] = []

    for face in faces:
        aligned = recognizer.alignCrop(frame, face)
        feature = recognizer.feature(aligned)
        name, score = match_face(recognizer, feature, known_faces, threshold)
        x, y, w, h = [int(v) for v in face[:4]]
        results.append(
            {
                "box": [x, y, w, h],
                "name": name,
                "score": round(score, 4),
                "confidence": score_to_percent(score),
                "known": name != "Unknown",
            }
        )

    return results


def process_frame(
    frame: np.ndarray,
    detector: cv2.FaceDetectorYN,
    recognizer: cv2.FaceRecognizerSF,
    known_faces: dict[str, list[np.ndarray]],
    threshold: float,
) -> list[str]:
    """Detect and recognize all faces in a frame, drawing overlays in place."""
    faces = detect_faces(detector, frame)
    detected_names: list[str] = []

    for face in faces:
        aligned = recognizer.alignCrop(frame, face)
        feature = recognizer.feature(aligned)
        name, score = match_face(recognizer, feature, known_faces, threshold)
        draw_face_box(frame, face, name, score)
        if name != "Unknown" and name not in detected_names:
            detected_names.append(name)

    return detected_names


def run_webcam(
    camera_index: int,
    detector: cv2.FaceDetectorYN,
    recognizer: cv2.FaceRecognizerSF,
    threshold: float,
) -> None:
    """Open the webcam and run live face recognition."""
    known_faces = load_known_faces(detector, recognizer)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    print("[Running] Press 'Q' or 'Esc' to quit, 'R' to reload faces, 'S' for snapshot.")
    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Warning] Failed to read frame from camera.")
                break

            frame = cv2.flip(frame, 1)  # Mirror view for natural webcam feel.
            detected_names = process_frame(
                frame, detector, recognizer, known_faces, threshold
            )

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            draw_hud(frame, fps, len(known_faces), detected_names, threshold)
            cv2.imshow("7-Face Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or Esc
                break
            elif key in (ord("r"), ord("R")):
                print("[Reload] Reloading reference faces...")
                known_faces = load_known_faces(detector, recognizer)
            elif key in (ord("s"), ord("S")):
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                snap_path = SNAPSHOTS_DIR / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(snap_path), frame)
                print(f"[Snapshot] Saved to {snap_path}")
            elif key in (ord("+"), ord("=")):
                threshold = min(0.80, round(threshold + 0.02, 2))
            elif key in (ord("-"), ord("_")):
                threshold = max(0.15, round(threshold - 0.02, 2))
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image(
    image_path: Path,
    detector: cv2.FaceDetectorYN,
    recognizer: cv2.FaceRecognizerSF,
    threshold: float,
) -> None:
    """Run face recognition on a single image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    known_faces = load_known_faces(detector, recognizer)
    detected = process_frame(frame, detector, recognizer, known_faces, threshold)
    print(f"[Image] Detected: {detected if detected else 'No known faces'}")

    cv2.imshow("7-Face Detector", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple webcam app to recognize up to 7 given people."
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam index (default: 0)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Cosine similarity threshold (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to test on a single image instead of webcam.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector_path, recognizer_path = ensure_models()
    detector, recognizer = create_models(detector_path, recognizer_path)

    if args.image is not None:
        run_image(args.image, detector, recognizer, args.threshold)
    else:
        run_webcam(args.camera, detector, recognizer, args.threshold)


if __name__ == "__main__":
    main()