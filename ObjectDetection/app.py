import threading
import time
import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)

WEIGHTS_PATH = "maskrcnn_coco_final_weights.pth"
DEFAULT_THRESH = 0.6

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

CLASS_NAMES = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]

model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))

# Keep references to the mask branch so we can skip it when masks are off.
_mask_roi_pool = model.roi_heads.mask_roi_pool
_mask_head = model.roi_heads.mask_head
_mask_predictor = model.roi_heads.mask_predictor

if device.type == "cuda":
    model.transform.min_size = (480,)
    model.transform.max_size = 640
else:
    model.transform.min_size = (320,)
    model.transform.max_size = 480

model.to(device).eval()
model_lock = threading.Lock()


def _class_color(label_id: int) -> str:
    """Deterministic vivid hex color per class ID."""
    hue = (label_id * 47) % 360
    return f"hsl({hue}, 85%, 55%)"


def _mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    """Convert a binary 2D mask to simplified polygon contours for canvas rendering."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 16:
            continue
        approx = cv2.approxPolyDP(cnt, 1.5, True)
        if len(approx) >= 3:
            polygons.append(approx.reshape(-1, 2).tolist())
    return polygons


@app.get("/")
def index():
    return render_template("index.html", device=device.type.upper())


@app.post("/api/detect")
def detect():
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' file"}), 400

    raw = request.files["image"].read()
    buf = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    try:
        thresh = float(request.form.get("threshold", DEFAULT_THRESH))
    except ValueError:
        thresh = DEFAULT_THRESH
    thresh = max(0.05, min(0.99, thresh))
    use_masks = request.form.get("masks", "false").lower() == "true"

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .to(device, non_blocking=True)
        .float()
        .div_(255.0)
    )

    t0 = time.perf_counter()
    with model_lock:
        if use_masks:
            model.roi_heads.mask_roi_pool = _mask_roi_pool
            model.roi_heads.mask_head = _mask_head
            model.roi_heads.mask_predictor = _mask_predictor
        else:
            model.roi_heads.mask_roi_pool = None
            model.roi_heads.mask_head = None
            model.roi_heads.mask_predictor = None

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model([tensor])[0]
            else:
                out = model([tensor])[0]

    inference_ms = (time.perf_counter() - t0) * 1000.0

    keep = out["scores"] >= thresh
    boxes = out["boxes"][keep].cpu().numpy().astype(int)
    labels = out["labels"][keep].cpu().numpy()
    scores = out["scores"][keep].cpu().numpy()
    masks = (
        (out["masks"][keep].squeeze(1) > 0.5).cpu().numpy()
        if use_masks and "masks" in out
        else None
    )

    detections = []
    for idx, (box, lab, sc) in enumerate(zip(boxes, labels, scores)):
        lab_int = int(lab)
        det = {
            "label": CLASS_NAMES[lab_int],
            "score": round(float(sc), 4),
            "box": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
            "color": _class_color(lab_int),
        }
        if masks is not None:
            det["polygons"] = _mask_to_polygons(masks[idx])
        detections.append(det)

    return jsonify(
        {
            "width": width,
            "height": height,
            "inference_ms": round(inference_ms, 1),
            "device": device.type.upper(),
            "detections": detections,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
