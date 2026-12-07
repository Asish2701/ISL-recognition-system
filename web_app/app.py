#!/usr/bin/env python3
import collections
import json
import logging
import random
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.realtime_interpreter import (
    SEQUENCE_LENGTH,
    extract_features,
)
from models.sequence_model import get_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = PROJECT_ROOT / "web_app" / "uploads"
app.config["UPLOAD_FOLDER"].mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
CONFIDENCE_THRESHOLD = 0.50
MIN_TOP2_MARGIN = 0.02

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = PROJECT_ROOT / "models" / "best_isl_include50.pt"
MAPPING_PATH = PROJECT_ROOT / "data" / "processed" / "class_mapping.json"

with open(MAPPING_PATH, "r", encoding="utf-8") as fh:
    mapping = {int(k): str(v) for k, v in json.load(fh).items()}
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
config = checkpoint.get("config", {})
model = get_model(
    num_classes=len(mapping),
    input_size=config.get("input_size", 258),
    hidden_size=config.get("hidden_size", 256),
    dropout=config.get("dropout", 0.4),
)
model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
model.to(DEVICE)
model.eval()
model_lock = threading.Lock()

live_state = {
    "running": False,
    "label": "",
    "confidence": 0.0,
    "sentence": [],
    "fps": 0.0,
}
frame_lock = threading.Lock()
latest_jpeg = None
capture_thread = None
uploaded_sequences: dict[str, np.ndarray] = {}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_sequence(sequence: np.ndarray):
    if np.count_nonzero(sequence) < 10:
        return None
    tensor = torch.from_numpy(sequence.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with model_lock:
        with torch.no_grad():
            probs = F.softmax(model(tensor), dim=-1)
    top_probs, top_indices = probs.topk(2, dim=-1)
    confidence = float(top_probs[0, 0].item())
    margin = float((top_probs[0, 0] - top_probs[0, 1]).item())
    label = mapping.get(int(top_indices[0, 0].item()), "Unknown")

    if confidence < CONFIDENCE_THRESHOLD or margin < MIN_TOP2_MARGIN:
        return None
    return label, confidence


def resample_sequence(frames: list[np.ndarray]) -> np.ndarray:
    if not frames:
        return np.zeros((SEQUENCE_LENGTH, 258), dtype=np.float32)
    arr = np.stack(frames).astype(np.float32)
    if len(arr) == SEQUENCE_LENGTH:
        return arr
    if len(arr) < SEQUENCE_LENGTH:
        result = np.zeros((SEQUENCE_LENGTH, 258), dtype=np.float32)
        result[:len(arr)] = arr
        return result
    indices = np.linspace(0, len(arr) - 1, num=SEQUENCE_LENGTH)
    result = np.empty((SEQUENCE_LENGTH, 258), dtype=np.float32)
    for feature in range(258):
        result[:, feature] = np.interp(indices, np.arange(len(arr)), arr[:, feature])
    return result


def camera_worker(camera_id: int = 0):
    global latest_jpeg
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        live_state["running"] = False
        logger.error("Unable to open camera %d", camera_id)
        return

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        buffer = collections.deque(maxlen=SEQUENCE_LENGTH)
        prev_prediction = None
        stable_count = 0
        inference_count = 0
        timer = time.perf_counter()
        live_state["running"] = True

        while live_state["running"]:
            ok, frame = cap.read()
            if not ok:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            buffer.append(extract_features(results))
            inference_count += 1

            if len(buffer) == SEQUENCE_LENGTH and inference_count % 3 == 0:
                prediction = predict_sequence(np.array(buffer, dtype=np.float32))
                if prediction:
                    label, confidence = prediction
                    if confidence >= CONFIDENCE_THRESHOLD:
                        live_state["label"] = label
                        live_state["confidence"] = confidence
                        if label == prev_prediction:
                            stable_count += 1
                        else:
                            prev_prediction = label
                            stable_count = 1
                        if stable_count >= 5:
                            sentence = live_state["sentence"]
                            if not sentence or sentence[-1] != label:
                                sentence.append(label)
                            stable_count = 0
                    else:
                        prev_prediction = None
                        stable_count = 0
                        live_state["label"] = ""
                        live_state["confidence"] = 0.0
                else:
                    prev_prediction = None
                    stable_count = 0

            elapsed = time.perf_counter() - timer
            timer = time.perf_counter()
            live_state["fps"] = 1.0 / max(elapsed, 1e-6)

            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with frame_lock:
                    latest_jpeg = encoded.tobytes()

    cap.release()
    live_state["running"] = False


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/camera/start", methods=["POST"])
def start_camera():
    global capture_thread
    if live_state["running"]:
        return jsonify({"ok": True, "running": True})
    live_state["sentence"] = []
    live_state["label"] = ""
    live_state["confidence"] = 0.0
    camera_id = int(request.json.get("camera_id", 0)) if request.is_json else 0
    capture_thread = threading.Thread(target=camera_worker, args=(camera_id,), daemon=True)
    capture_thread.start()
    return jsonify({"ok": True, "running": True})


@app.route("/api/camera/stop", methods=["POST"])
def stop_camera():
    live_state["running"] = False
    return jsonify({"ok": True, "running": False})


@app.route("/api/camera/status")
def camera_status():
    return jsonify(live_state)


@app.route("/api/camera/clear", methods=["POST"])
def clear_caption():
    live_state["sentence"] = []
    live_state["label"] = ""
    live_state["confidence"] = 0.0
    return jsonify({"ok": True})


@app.route("/video_feed")
def video_feed():
    def frames():
        while True:
            with frame_lock:
                jpeg = latest_jpeg
            if jpeg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.033)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def extract_video_sequence(video_path: Path) -> tuple[int, list[np.ndarray], np.ndarray]:
    """Extract per-frame 258-D features and resampled [30, 258] sequence from a video."""
    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(str(video_path))
    extracted_frames: list[np.ndarray] = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True
            extracted_frames.append(extract_features(results))
    cap.release()

    sequence = resample_sequence(extracted_frames)
    return total_frames, extracted_frames, sequence


def _sample_replay_batch(target_class: int, max_samples: int = 24) -> tuple[list[np.ndarray], list[int]]:
    """Sample a small replay batch from data/processed/train to prevent catastrophic forgetting."""
    train_root = PROJECT_ROOT / "data" / "processed" / "train"
    if not train_root.exists():
        return [], []
    candidates: list[tuple[Path, int]] = []
    for class_dir in train_root.iterdir():
        if not class_dir.is_dir() or not class_dir.name.isdigit():
            continue
        cls_idx = int(class_dir.name)
        for npy_file in class_dir.glob("*.npy"):
            candidates.append((npy_file, cls_idx))
    if not candidates:
        return [], []
    chosen = random.sample(candidates, min(max_samples, len(candidates)))
    seqs, labels = [], []
    for path, cls_idx in chosen:
        try:
            arr = np.load(path).astype(np.float32)
            if arr.shape == (SEQUENCE_LENGTH, 258):
                seqs.append(arr)
                labels.append(cls_idx)
        except Exception:
            continue
    return seqs, labels


def _clean_label(raw_label: str) -> str:
    """Strip leading numeric prefix (e.g. '48. Hello' -> 'Hello') for clean display."""
    if ". " in raw_label and raw_label.split(". ", 1)[0].isdigit():
        return raw_label.split(". ", 1)[1].strip()
    return raw_label.strip()


@app.route("/api/classes")
def list_classes():
    items = [
        {"idx": idx, "label": label, "display": _clean_label(label)}
        for idx, label in mapping.items()
    ]
    items.sort(key=lambda item: item["display"].lower())
    return jsonify({"ok": True, "classes": items})


@app.route("/api/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"ok": False, "error": "No video file supplied."}), 400
    upload = request.files["video"]
    if not upload.filename:
        return jsonify({"ok": False, "error": "No file selected."}), 400
    if not allowed_file(upload.filename):
        return jsonify({"ok": False, "error": "Unsupported format. Use MP4, AVI, MOV, MKV, or WebM."}), 400

    filename = secure_filename(upload.filename)
    saved_path = app.config["UPLOAD_FOLDER"] / filename
    upload.save(saved_path)

    total_frames, extracted_frames, sequence = extract_video_sequence(saved_path)
    uploaded_sequences[filename] = sequence
    prediction = predict_sequence(sequence)

    timeline = []
    window_predictions = []
    if len(extracted_frames) >= SEQUENCE_LENGTH:
        for start in range(0, len(extracted_frames) - SEQUENCE_LENGTH + 1, SEQUENCE_LENGTH // 2):
            window = np.stack(extracted_frames[start:start + SEQUENCE_LENGTH])
            if len(window) == SEQUENCE_LENGTH:
                item = predict_sequence(window)
                if item:
                    label, confidence = item
                    window_predictions.append((label, confidence))
                    timeline.append({"frame": start, "label": label, "confidence": round(confidence, 4)})

    consensus_label = None
    consensus_confidence = 0.0
    if window_predictions:
        from collections import Counter
        counts = Counter(label for label, _ in window_predictions)
        label, occurrences = counts.most_common(1)[0]
        matching = [confidence for candidate, confidence in window_predictions if candidate == label]
        if occurrences >= 1:
            consensus_confidence = float(np.mean(matching))
            consensus_label = label

    best_label = consensus_label
    best_confidence = consensus_confidence
    if prediction and not consensus_label:
        best_label = prediction[0]
        best_confidence = prediction[1]

    if best_label is None:
        best_label = None
        best_confidence = 0.0

    return jsonify({
        "ok": True,
        "filename": filename,
        "source_frames": total_frames,
        "extracted_frames": len(extracted_frames),
        "label": best_label,
        "confidence": round(best_confidence, 4),
        "timeline": timeline,
    })


@app.route("/api/reinforce", methods=["POST"])
def reinforce_model():
    """Save user-corrected sample and perform replay-regularized fine-tuning."""
    data = request.get_json(silent=True) or {}
    filename = secure_filename(str(data.get("filename", "")))
    if not filename:
        return jsonify({"ok": False, "error": "Missing video filename."}), 400

    try:
        class_idx = int(data.get("class_idx"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid class index."}), 400

    if class_idx not in mapping:
        return jsonify({"ok": False, "error": f"Unknown class index: {class_idx}"}), 400

    video_path = app.config["UPLOAD_FOLDER"] / filename
    if not video_path.exists():
        return jsonify({"ok": False, "error": "Uploaded video not found on server."}), 404

    sequence = uploaded_sequences.get(filename)
    if sequence is None:
        _, _, sequence = extract_video_sequence(video_path)
        uploaded_sequences[filename] = sequence

    if np.count_nonzero(sequence) < 10:
        return jsonify({"ok": False, "error": "No valid skeletal landmarks detected in this video."}), 400

    # 1. Persist corrected sequence to training set
    train_class_dir = PROJECT_ROOT / "data" / "processed" / "train" / str(class_idx)
    train_class_dir.mkdir(parents=True, exist_ok=True)
    npy_path = train_class_dir / f"reinforce_{Path(filename).stem}.npy"
    np.save(str(npy_path), sequence.astype(np.float32))

    # 2. Replay-regularized online fine-tuning
    replay_seqs, replay_labels = _sample_replay_batch(class_idx, max_samples=24)
    batch_seqs = [sequence] * 4 + replay_seqs
    batch_labels = [class_idx] * 4 + replay_labels

    x_batch = torch.from_numpy(np.stack(batch_seqs).astype(np.float32)).to(DEVICE)
    y_batch = torch.tensor(batch_labels, dtype=torch.long, device=DEVICE)

    with model_lock:
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
        for _ in range(12):
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
        model.eval()

        # Persist updated checkpoint
        checkpoint["model_state_dict"] = model.state_dict()
        torch.save(checkpoint, MODEL_PATH)

        # Evaluate updated prediction on the corrected video
        with torch.no_grad():
            probs = F.softmax(model(torch.from_numpy(sequence).unsqueeze(0).to(DEVICE)), dim=-1)
            conf, pred = probs.max(dim=-1)
            new_label = mapping.get(int(pred.item()), "Unknown")
            new_conf = float(conf.item())

    logger.info(
        "Reinforced model with '%s' -> class %d (%s); new pred='%s' (%.1f%%)",
        filename, class_idx, mapping[class_idx], new_label, new_conf * 100,
    )
    return jsonify({
        "ok": True,
        "corrected_label": mapping[class_idx],
        "new_prediction": new_label,
        "new_confidence": round(new_conf, 4),
        "saved_npy": str(npy_path.relative_to(PROJECT_ROOT)),
    })


@app.route('/uploads/<path:filename>')
def uploaded_video(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
