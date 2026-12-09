"""Flask web application for the 7-Face Webcam Detector."""

import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

import app as core

flask_app = Flask(__name__)
flask_app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

_model_lock = threading.Lock()
_detector_path, _recognizer_path = core.ensure_models()
_detector, _recognizer = core.create_models(_detector_path, _recognizer_path)
_known_faces = core.load_known_faces(_detector, _recognizer)


def _sanitize_name(raw_name: str) -> str:
    """Keep person folder names safe and readable."""
    cleaned = re.sub(r"[^a-zA-Z0-9 _-]+", "", raw_name).strip()
    return cleaned[:40]


def _reload_faces() -> dict[str, list[np.ndarray]]:
    """Reload reference embeddings from faces/ under the model lock."""
    global _known_faces
    with _model_lock:
        _known_faces = core.load_known_faces(_detector, _recognizer)
        return _known_faces


def _people_summary() -> list[dict]:
    """Return loaded people with their reference photo counts."""
    with _model_lock:
        return [
            {"name": name, "photos": len(embs)}
            for name, embs in _known_faces.items()
        ]


@flask_app.route("/")
def index():
    """Serve the main web UI."""
    return render_template(
        "index.html",
        max_people=core.MAX_PEOPLE,
        default_threshold=core.DEFAULT_THRESHOLD,
    )


@flask_app.route("/api/people", methods=["GET"])
def get_people():
    """List currently loaded people (up to 7)."""
    return jsonify(
        {
            "people": _people_summary(),
            "max_people": core.MAX_PEOPLE,
            "default_threshold": core.DEFAULT_THRESHOLD,
        }
    )


@flask_app.route("/api/people", methods=["POST"])
def add_person():
    """Upload one or more photos for a person and reload embeddings."""
    name = _sanitize_name(request.form.get("name", ""))
    if not name:
        return jsonify({"error": "Please enter a valid name."}), 400

    files = request.files.getlist("photos")
    if not files or all(not f.filename for f in files):
        return jsonify({"error": "Please select at least one photo."}), 400

    person_dir = core.FACES_DIR / name
    with _model_lock:
        existing_loaded = set(_known_faces.keys())
    if name not in existing_loaded and len(existing_loaded) >= core.MAX_PEOPLE:
        return (
            jsonify(
                {
                    "error": (
                        f"Maximum of {core.MAX_PEOPLE} people reached. "
                        "Delete someone first to add a new person."
                    )
                }
            ),
            400,
        )

    person_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for idx, file in enumerate(files):
        if not file.filename:
            continue
        ext = Path(file.filename).suffix.lower()
        if ext not in core.IMAGE_EXTENSIONS:
            ext = ".jpg"
        dest = person_dir / f"{int(time.time() * 1000)}_{idx}{ext}"
        file.save(str(dest))
        saved_count += 1

    if saved_count == 0:
        return jsonify({"error": "No valid image files uploaded."}), 400

    _reload_faces()
    loaded_names = {p["name"] for p in _people_summary()}
    if name not in loaded_names:
        return (
            jsonify(
                {
                    "error": (
                        "Photo(s) saved, but no clear face was detected. "
                        "Try a front-facing, well-lit photo."
                    ),
                    "people": _people_summary(),
                }
            ),
            422,
        )

    return jsonify({"people": _people_summary(), "saved": saved_count})


@flask_app.route("/api/people/<name>", methods=["DELETE"])
def delete_person(name: str):
    """Delete a person's folder from faces/ and reload."""
    safe_name = _sanitize_name(name)
    if not safe_name:
        return jsonify({"error": "Invalid name."}), 400

    target = (core.FACES_DIR / safe_name).resolve()
    faces_root = core.FACES_DIR.resolve()
    if faces_root not in target.parents or not target.exists():
        return jsonify({"error": "Person not found."}), 404

    shutil.rmtree(target)
    _reload_faces()
    return jsonify({"people": _people_summary()})


@flask_app.route("/api/reload", methods=["POST"])
def reload_faces_route():
    """Reload all reference photos from the faces/ directory."""
    _reload_faces()
    return jsonify({"people": _people_summary()})


@flask_app.route("/api/recognize", methods=["POST"])
def recognize_frame():
    """Recognize faces in a single uploaded webcam frame."""
    file = request.files.get("frame")
    if file is None:
        return jsonify({"error": "Missing frame."}), 400

    raw = np.frombuffer(file.read(), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode image frame."}), 400

    try:
        threshold = float(request.form.get("threshold", core.DEFAULT_THRESHOLD))
    except ValueError:
        threshold = core.DEFAULT_THRESHOLD
    threshold = max(0.15, min(0.85, threshold))

    start = time.perf_counter()
    with _model_lock:
        faces = core.recognize_faces(
            frame, _detector, _recognizer, _known_faces, threshold
        )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)

    return jsonify(
        {
            "faces": faces,
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "elapsed_ms": elapsed_ms,
        }
    )


if __name__ == "__main__":
    print("[Web] Starting 7-Face Detector at http://127.0.0.1:5000")
    flask_app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
