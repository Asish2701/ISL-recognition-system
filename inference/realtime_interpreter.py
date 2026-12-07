#!/usr/bin/env python3
"""
Real-time ISL (Indian Sign Language) interpreter.

Captures webcam frames, extracts MediaPipe Holistic landmarks, runs inference
through a trained ISLSequenceClassifier, and renders a live caption banner
with debounced predictions.
"""

import argparse
import collections
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Ensure the project root is importable so we can load the model class
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.sequence_model import get_model  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants matching the training pipeline
# ---------------------------------------------------------------------------
NUM_POSE_LANDMARKS = 33
NUM_HAND_LANDMARKS = 21
POSE_FEATURES_PER_LM = 4        # x, y, z, visibility
HAND_FEATURES_PER_LM = 3        # x, y, z
POSE_FEATURES = NUM_POSE_LANDMARKS * POSE_FEATURES_PER_LM   # 132
HAND_FEATURES = NUM_HAND_LANDMARKS * HAND_FEATURES_PER_LM   #  63
TOTAL_FEATURES = POSE_FEATURES + 2 * HAND_FEATURES          # 258
SEQUENCE_LENGTH = 30

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12


# ═══════════════════════════════════════════════════════════════════════════
# Landmark extraction & normalisation
# ═══════════════════════════════════════════════════════════════════════════

def _extract_pose(pose_landmarks) -> np.ndarray:
    """Return (132,) array of [x,y,z,vis] × 33 pose landmarks, or zeros."""
    if pose_landmarks is None:
        return np.zeros(POSE_FEATURES, dtype=np.float32)
    arr = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_landmarks.landmark],
        dtype=np.float32,
    )
    return arr.flatten()


def _extract_hand(hand_landmarks) -> np.ndarray:
    """Return (63,) array of [x,y,z] × 21 hand landmarks, or zeros."""
    if hand_landmarks is None:
        return np.zeros(HAND_FEATURES, dtype=np.float32)
    arr = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    return arr.flatten()


def _normalise_shoulders(features: np.ndarray) -> np.ndarray:
    """Shoulder-midpoint & shoulder-width normalisation (matches training).

    Modifies *a copy* so the original frame buffer stays clean.
    """
    feat = features.copy()

    # Pose landmarks live at indices 0..131, each group of 4 = [x, y, z, vis]
    pose = feat[:POSE_FEATURES].reshape(NUM_POSE_LANDMARKS, POSE_FEATURES_PER_LM)

    left_sh = pose[LEFT_SHOULDER_IDX, :3]
    right_sh = pose[RIGHT_SHOULDER_IDX, :3]

    # Check both shoulders are detected (non-zero)
    if np.allclose(left_sh, 0.0) and np.allclose(right_sh, 0.0):
        return feat  # skip normalisation

    midpoint = (left_sh + right_sh) / 2.0
    shoulder_width = np.linalg.norm(left_sh - right_sh)
    if shoulder_width < 1e-6:
        return feat  # degenerate — skip

    # --- Subtract midpoint from all (x,y,z) coordinates -----------------

    # Pose: groups of 4 → touch only xyz (indices 0-2 of each group)
    for i in range(NUM_POSE_LANDMARKS):
        base = i * POSE_FEATURES_PER_LM
        feat[base:base + 3] -= midpoint
        feat[base:base + 3] /= shoulder_width

    # Left hand: groups of 3
    lh_start = POSE_FEATURES
    for i in range(NUM_HAND_LANDMARKS):
        base = lh_start + i * HAND_FEATURES_PER_LM
        feat[base:base + 3] -= midpoint
        feat[base:base + 3] /= shoulder_width

    # Right hand: groups of 3
    rh_start = POSE_FEATURES + HAND_FEATURES
    for i in range(NUM_HAND_LANDMARKS):
        base = rh_start + i * HAND_FEATURES_PER_LM
        feat[base:base + 3] -= midpoint
        feat[base:base + 3] /= shoulder_width

    return feat


def extract_features(results) -> np.ndarray:
    """Combine pose + left-hand + right-hand into a (258,) normalised vector."""
    pose = _extract_pose(results.pose_landmarks)
    left_hand = _extract_hand(results.left_hand_landmarks)
    right_hand = _extract_hand(results.right_hand_landmarks)

    features = np.concatenate([pose, left_hand, right_hand])
    features = _normalise_shoulders(features)
    return features


# ═══════════════════════════════════════════════════════════════════════════
# Model loading
# ═══════════════════════════════════════════════════════════════════════════

def load_model(model_path: Path, class_mapping_path: Path, device: torch.device):
    """Load checkpoint + class mapping.  Returns (model, idx_to_label)."""
    # -- Class mapping --
    with open(class_mapping_path, "r", encoding="utf-8") as f:
        class_mapping: dict = json.load(f)
    # Ensure keys are ints → label strings
    idx_to_label = {int(k): str(v) for k, v in class_mapping.items()}
    num_classes = len(idx_to_label)
    logger.info("Loaded %d classes from %s", num_classes, class_mapping_path)

    # -- Checkpoint --
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("config", {})

    model = get_model(
        num_classes=num_classes,
        input_size=config.get("input_size", TOTAL_FEATURES),
        hidden_size=config.get("hidden_size", 256),
        dropout=config.get("dropout", 0.4),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logger.info("Model loaded from %s (device=%s)", model_path, device)
    return model, idx_to_label


# ═══════════════════════════════════════════════════════════════════════════
# Caption-banner rendering
# ═══════════════════════════════════════════════════════════════════════════

def _draw_banner(
    frame: np.ndarray,
    active_word: str,
    confidence: float,
    sentence: str,
) -> np.ndarray:
    """Render a semi-transparent caption banner at the bottom of *frame*."""
    h, w = frame.shape[:2]
    banner_h = 100
    overlay = frame.copy()

    # Semi-transparent dark rectangle
    cv2.rectangle(overlay, (0, h - banner_h), (w, h), (0, 0, 0), cv2.FILLED)
    alpha = 0.65
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Active word + confidence (large, green)
    if active_word:
        label = f"{active_word}  ({confidence * 100:.1f}%)"
        cv2.putText(frame, label, (20, h - banner_h + 35),
                    font, 1.0, (0, 255, 100), 2, cv2.LINE_AA)

    # Rolling sentence history (smaller, white)
    if sentence:
        # Truncate to fit window width roughly
        max_chars = w // 12
        display = sentence if len(sentence) <= max_chars else "..." + sentence[-(max_chars - 3):]
        cv2.putText(frame, display, (20, h - banner_h + 75),
                    font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # Shortcuts hint (top-left)
    cv2.putText(frame, "q=quit  c=clear", (w - 200, 25),
                font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    return frame


# ═══════════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time ISL sign-language interpreter with live captions",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=_PROJECT_ROOT / "models" / "best_isl_include50.pt",
        help="Path to trained .pt checkpoint",
    )
    parser.add_argument(
        "--class_mapping",
        type=Path,
        default=_PROJECT_ROOT / "data" / "processed" / "class_mapping.json",
        help="Path to class_mapping.json",
    )
    parser.add_argument(
        "--camera_id",
        type=int,
        default=0,
        help="OpenCV VideoCapture device index",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.80,
        help="Minimum softmax confidence to consider a prediction",
    )
    parser.add_argument(
        "--stability_frames",
        type=int,
        default=5,
        help="Consecutive frames with same top prediction before accepting",
    )
    args = parser.parse_args()

    # ----- Device --------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ----- Load model & mapping -----------------------------------------
    model, idx_to_label = load_model(args.model_path, args.class_mapping, device)

    # ----- MediaPipe Holistic -------------------------------------------
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_drawing = mp.solutions.drawing_utils

    # ----- Rolling buffer -----------------------------------------------
    frame_buffer: collections.deque = collections.deque(maxlen=SEQUENCE_LENGTH)

    # ----- Debounce state -----------------------------------------------
    prev_pred_idx: int | None = None
    consecutive_count: int = 0
    accepted_words: list[str] = []

    # ----- Active display state -----------------------------------------
    active_word: str = ""
    active_conf: float = 0.0

    # ----- Webcam -------------------------------------------------------
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        logger.error("Cannot open camera %d", args.camera_id)
        sys.exit(1)

    logger.info("Camera %d opened — press 'q' to quit, 'c' to clear captions", args.camera_id)
    fps_timer = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame grab failed — retrying")
                continue

            # Convert BGR → RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            # Draw landmarks (optional visual feedback)
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(frame, results.pose_landmarks,
                                          mp_holistic.POSE_CONNECTIONS)
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.left_hand_landmarks,
                                          mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.right_hand_landmarks,
                                          mp_holistic.HAND_CONNECTIONS)

            # Extract & buffer
            features = extract_features(results)
            frame_buffer.append(features)

            # ----- Inference (only when buffer full) --------------------
            if len(frame_buffer) == SEQUENCE_LENGTH:
                seq = np.array(frame_buffer, dtype=np.float32)            # (30, 258)
                tensor = torch.from_numpy(seq).unsqueeze(0).to(device)    # (1, 30, 258)

                with torch.no_grad():
                    logits = model(tensor)                                 # (1, C)
                    probs = F.softmax(logits, dim=-1)
                    conf, pred_idx = probs.max(dim=-1)
                    conf = conf.item()
                    pred_idx = pred_idx.item()

                pred_label = idx_to_label.get(pred_idx, f"class_{pred_idx}")

                # ---- Debounce logic --------------------------------
                if conf >= args.confidence_threshold:
                    active_word = pred_label
                    active_conf = conf

                    if pred_idx == prev_pred_idx:
                        consecutive_count += 1
                    else:
                        consecutive_count = 1
                        prev_pred_idx = pred_idx

                    if consecutive_count == args.stability_frames:
                        # Accept this word (only once per stable streak)
                        if not accepted_words or accepted_words[-1] != pred_label:
                            accepted_words.append(pred_label)
                            logger.info("Accepted: '%s' (%.1f%%)",
                                        pred_label, conf * 100)
                else:
                    # Below threshold — reset
                    active_word = ""
                    active_conf = 0.0
                    prev_pred_idx = None
                    consecutive_count = 0

            # ----- Render banner ----------------------------------------
            sentence = " ".join(accepted_words)
            frame = _draw_banner(frame, active_word, active_conf, sentence)

            # FPS counter (top-left)
            now = time.perf_counter()
            fps = 1.0 / max(now - fps_timer, 1e-9)
            fps_timer = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1,
                        cv2.LINE_AA)

            cv2.imshow("ISL Real-Time Interpreter", frame)

            # ----- Keyboard input ---------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit requested")
                break
            elif key == ord("c"):
                accepted_words.clear()
                active_word = ""
                active_conf = 0.0
                prev_pred_idx = None
                consecutive_count = 0
                logger.info("Captions cleared")

    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down")
    finally:
        holistic.close()
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Resources released — goodbye")


if __name__ == "__main__":
    main()
