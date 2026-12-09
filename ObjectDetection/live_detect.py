import sys
import threading
import time
import cv2
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

WEIGHTS_PATH = "maskrcnn_coco_final_weights.pth"
SCORE_THRESH = 0.95
USE_MASKS = False          # masks look cool but cost speed; set True if you have a GPU
CAMERA_INDEX = 0           # or a video file path, e.g. "video.mp4"
CAM_WIDTH = 640
CAM_HEIGHT = 480

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

# Class names, indexed by COCO category id (same ids your model was trained/evaluated with)
CLASS_NAMES = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]

model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))

if not USE_MASKS:
    # Drop the mask branch entirely for a big speedup (do this AFTER loading weights)
    model.roi_heads.mask_roi_pool = None
    model.roi_heads.mask_head = None
    model.roi_heads.mask_predictor = None

# Smaller input = faster. Use 480x640 on GPU, 320x480 on CPU.
if device.type == "cuda":
    model.transform.min_size = (480,)
    model.transform.max_size = 640
else:
    model.transform.min_size = (320,)
    model.transform.max_size = 480

model.to(device).eval()


def open_capture(source):
    if isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera/video source")

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class LatestFrameCapture:
    """Continuously grabs frames in a background thread so cap.read() never stalls or buffers stale frames."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.ok, self.frame = cap.read()
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok = ok
                if ok:
                    self.frame = frame
            if not ok:
                break

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()


def run_inference(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device, non_blocking=True).float().div_(255.0)
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model([tensor])[0]
        else:
            out = model([tensor])[0]

    keep = out["scores"] >= SCORE_THRESH
    boxes = out["boxes"][keep].cpu().numpy().astype(int)
    labels = out["labels"][keep].cpu().numpy()
    scores = out["scores"][keep].cpu().numpy()
    masks = (out["masks"][keep].squeeze(1) > 0.5).cpu().numpy() if USE_MASKS else None
    return boxes, labels, scores, masks


def draw_detections(frame, boxes, labels, scores, masks):
    if USE_MASKS and masks is not None:
        for m in masks:
            frame[m] = (0.6 * frame[m] + 0.4 * 255 * torch.tensor([0, 1, 0]).numpy()).astype("uint8")

    for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{CLASS_NAMES[lab]} {sc:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


cap = open_capture(CAMERA_INDEX)
is_live = isinstance(CAMERA_INDEX, int)

if is_live:
    stream = LatestFrameCapture(cap)
    latest_frame = None
    frame_lock = threading.Lock()
    det_lock = threading.Lock()
    latest_det = ([], [], [], None)
    det_fps = 0.0
    stop_event = threading.Event()

    def detector_worker():
        global latest_det, det_fps
        last_seen_id = None
        while not stop_event.is_set():
            with frame_lock:
                frame = latest_frame
            if frame is None or id(frame) == last_seen_id:
                time.sleep(0.002)
                continue
            last_seen_id = id(frame)
            t0 = time.perf_counter()
            res = run_inference(frame)
            dt = time.perf_counter() - t0
            with det_lock:
                latest_det = res
                det_fps = 1.0 / max(dt, 1e-6)

    worker = threading.Thread(target=detector_worker, daemon=True)
    worker.start()

    prev = time.perf_counter()
    try:
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                break

            with frame_lock:
                latest_frame = frame.copy()

            with det_lock:
                boxes, labels, scores, masks = latest_det
                cur_det_fps = det_fps

            draw_detections(frame, boxes, labels, scores, masks)

            now = time.perf_counter()
            cam_fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"Cam: {cam_fps:.1f} FPS | Det ({device.type}): {cur_det_fps:.1f} FPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("Mask R-CNN live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stop_event.set()
        worker.join(timeout=1.0)
        stream.release()
        cv2.destroyAllWindows()
else:
    prev = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            boxes, labels, scores, masks = run_inference(frame)
            draw_detections(frame, boxes, labels, scores, masks)

            now = time.perf_counter()
            cv2.putText(frame, f"{1.0 / max(now - prev, 1e-6):.1f} FPS ({device.type})", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            prev = now

            cv2.imshow("Mask R-CNN live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()