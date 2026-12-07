#!/usr/bin/env python3
"""
prepare_include50.py — INCLUDE-50 Data Preparation Pipeline

Parses INCLUDE-50 dataset manifests, extracts MediaPipe Holistic landmarks from
video clips, normalises to shoulder midpoint / width, resamples to 30 frames,
and saves .npy feature arrays for training.

Usage:
    # Process the full INCLUDE-50 dataset
    python -m data_collection.prepare_include50 --dataset_dir data/raw/INCLUDE

    # Record a custom webcam sample
    python -m data_collection.prepare_include50 --record_custom
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_POSE_LANDMARKS = 33
NUM_HAND_LANDMARKS = 21
POSE_FEATURES = NUM_POSE_LANDMARKS * 4       # x, y, z, visibility  → 132
HAND_FEATURES = NUM_HAND_LANDMARKS * 3        # x, y, z              →  63
TOTAL_FEATURES = POSE_FEATURES + 2 * HAND_FEATURES  # 258
TARGET_FRAMES = 30
VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".MOV"}

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12

logger = logging.getLogger("prepare_include50")

# ---------------------------------------------------------------------------
# MediaPipe helpers
# ---------------------------------------------------------------------------


def _require_mediapipe() -> None:
    """Abort early if mediapipe is not installed."""
    if not _MP_AVAILABLE:
        logger.error(
            "mediapipe is required but not installed. "
            "Install it with:  pip install mediapipe"
        )
        sys.exit(1)


def _create_holistic():
    """Return a configured MediaPipe Holistic instance."""
    _require_mediapipe()
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
        return mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    try:
        import mediapipe.python.solutions.holistic as mp_holistic
        return mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except (ImportError, AttributeError):
        pass

    raise RuntimeError(
        "MediaPipe 'solutions.holistic' is not available in this Python environment. "
        "Use Python 3.11/3.10 (such as Anaconda: C:\\Users\\ss211\\anaconda3\\python.exe) "
        "which provides native mediapipe.solutions support."
    )


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _landmarks_to_array(
    pose_landmarks,
    left_hand_landmarks,
    right_hand_landmarks,
) -> np.ndarray:
    """Convert one frame of MediaPipe results into a flat (258,) array.

    Layout:
        [0:132]   — 33 pose landmarks × (x, y, z, visibility)
        [132:195] — 21 left‑hand landmarks × (x, y, z)
        [195:258] — 21 right‑hand landmarks × (x, y, z)
    """
    frame = np.zeros(TOTAL_FEATURES, dtype=np.float32)

    if pose_landmarks is not None:
        for i, lm in enumerate(pose_landmarks.landmark):
            base = i * 4
            frame[base]     = lm.x
            frame[base + 1] = lm.y
            frame[base + 2] = lm.z
            frame[base + 3] = lm.visibility

    if left_hand_landmarks is not None:
        for i, lm in enumerate(left_hand_landmarks.landmark):
            base = POSE_FEATURES + i * 3
            frame[base]     = lm.x
            frame[base + 1] = lm.y
            frame[base + 2] = lm.z

    if right_hand_landmarks is not None:
        for i, lm in enumerate(right_hand_landmarks.landmark):
            base = POSE_FEATURES + HAND_FEATURES + i * 3
            frame[base]     = lm.x
            frame[base + 1] = lm.y
            frame[base + 2] = lm.z

    return frame


def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Shoulder-midpoint & shoulder-width normalisation for a single frame.

    * Compute midpoint of left shoulder (landmark 11) and right shoulder
      (landmark 12).
    * Subtract midpoint from every (x, y, z) coordinate.
    * Divide by shoulder width for scale invariance.  If shoulder width
      is near zero (no pose detected) the frame is returned as-is.
    """
    # Shoulder positions from pose (x, y, z — ignoring visibility for position)
    l_sh = frame[LEFT_SHOULDER_IDX * 4 : LEFT_SHOULDER_IDX * 4 + 3].copy()
    r_sh = frame[RIGHT_SHOULDER_IDX * 4 : RIGHT_SHOULDER_IDX * 4 + 3].copy()

    midpoint = (l_sh + r_sh) / 2.0
    shoulder_width = float(np.linalg.norm(l_sh - r_sh))

    if shoulder_width < 1e-6:
        return frame  # no reliable pose — keep raw

    out = frame.copy()

    # --- Pose landmarks (33 × 4) — shift x,y,z; leave visibility unchanged ---
    for i in range(NUM_POSE_LANDMARKS):
        base = i * 4
        out[base:base + 3] -= midpoint
        out[base:base + 3] /= shoulder_width

    # --- Left hand (21 × 3) ---
    offset = POSE_FEATURES
    for i in range(NUM_HAND_LANDMARKS):
        base = offset + i * 3
        out[base:base + 3] -= midpoint
        out[base:base + 3] /= shoulder_width

    # --- Right hand (21 × 3) ---
    offset = POSE_FEATURES + HAND_FEATURES
    for i in range(NUM_HAND_LANDMARKS):
        base = offset + i * 3
        out[base:base + 3] -= midpoint
        out[base:base + 3] /= shoulder_width

    return out


def _resample_or_pad(frames: np.ndarray, target: int = TARGET_FRAMES) -> np.ndarray:
    """Resample longer sequences / zero-pad shorter ones to exactly *target* frames.

    Returns an array of shape (target, TOTAL_FEATURES).
    """
    n = frames.shape[0]
    if n == 0:
        return np.zeros((target, TOTAL_FEATURES), dtype=np.float32)

    if n == target:
        return frames

    if n < target:
        # Zero-pad at the end
        padded = np.zeros((target, TOTAL_FEATURES), dtype=np.float32)
        padded[:n] = frames
        return padded

    # n > target → linearly interpolate each feature channel to target frames
    old_indices = np.linspace(0, n - 1, num=n)
    new_indices = np.linspace(0, n - 1, num=target)
    resampled = np.zeros((target, TOTAL_FEATURES), dtype=np.float32)
    for feat in range(TOTAL_FEATURES):
        resampled[:, feat] = np.interp(new_indices, old_indices, frames[:, feat])
    return resampled


def extract_landmarks_from_video(
    video_path: Path,
    holistic: "mp.solutions.holistic.Holistic",
) -> np.ndarray:
    """Extract normalised, resampled landmark features from a video file.

    Returns:
        np.ndarray of shape (TARGET_FRAMES, TOTAL_FEATURES).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Cannot open video: %s", video_path)
        return np.zeros((TARGET_FRAMES, TOTAL_FEATURES), dtype=np.float32)

    raw_frames: List[np.ndarray] = []
    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            vec = _landmarks_to_array(
                results.pose_landmarks,
                results.left_hand_landmarks,
                results.right_hand_landmarks,
            )
            vec = _normalize_frame(vec)
            raw_frames.append(vec)
    finally:
        cap.release()

    if not raw_frames:
        logger.warning("No frames read from %s", video_path)
        return np.zeros((TARGET_FRAMES, TOTAL_FEATURES), dtype=np.float32)

    stacked = np.stack(raw_frames, axis=0)  # (N, 258)
    return _resample_or_pad(stacked, TARGET_FRAMES)


# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------


def _discover_videos(directory: Path) -> List[Path]:
    """Recursively find video files under *directory*."""
    videos: List[Path] = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(directory.rglob(f"*{ext}"))
    return sorted(set(videos))


def _load_train_test_csvs(
    dataset_dir: Path,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """Load from ``train_test_paths/`` CSVs (766 train / 192 test).

    Expected CSV columns: ``path`` (relative to dataset_dir) and ``label``
    (or ``class`` / ``word``).  Returns lists of (video_path, label).
    """
    csv_dir = dataset_dir / "train_test_paths"
    train_csv = None
    test_csv = None
    for f in csv_dir.iterdir():
        name_lower = f.name.lower()
        if "train" in name_lower and f.suffix == ".csv":
            train_csv = f
        elif "test" in name_lower and f.suffix == ".csv":
            test_csv = f

    if train_csv is None or test_csv is None:
        raise FileNotFoundError(
            f"Expected train and test CSVs in {csv_dir}. "
            f"Found: {list(csv_dir.iterdir())}"
        )

    def _parse(csv_path: Path) -> List[Tuple[Path, str]]:
        df = pd.read_csv(csv_path)
        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]
        path_col = next(
            (c for c in df.columns if c in {"path", "video_path", "file", "filename"}),
            df.columns[0],
        )
        label_col = next(
            (c for c in df.columns if c in {"label", "class", "word", "gloss"}),
            df.columns[1],
        )
        entries: List[Tuple[Path, str]] = []
        for _, row in df.iterrows():
            vp = dataset_dir / str(row[path_col]).strip()
            lbl = str(row[label_col]).strip()
            entries.append((vp, lbl))
        return entries

    return _parse(train_csv), _parse(test_csv)


def _load_metadata_csv(
    dataset_dir: Path,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """Load from a metadata CSV that has an ``include_50`` filter column.

    Rows where ``include_50`` is truthy are selected.  An optional ``split``
    column (train / test) is used; if absent, an 80/20 split is applied.
    """
    candidates = list(dataset_dir.glob("*.csv"))
    meta_csv: Optional[Path] = None
    for c in candidates:
        df_peek = pd.read_csv(c, nrows=5)
        cols_lower = [col.strip().lower() for col in df_peek.columns]
        if "include_50" in cols_lower or "include50" in cols_lower:
            meta_csv = c
            break

    if meta_csv is None:
        raise FileNotFoundError(
            "No metadata CSV with 'include_50' column found in " + str(dataset_dir)
        )

    df = pd.read_csv(meta_csv)
    df.columns = [c.strip().lower() for c in df.columns]

    filter_col = "include_50" if "include_50" in df.columns else "include50"
    df = df[df[filter_col].astype(bool)].copy()

    path_col = next(
        (c for c in df.columns if c in {"path", "video_path", "file", "filename"}),
        df.columns[0],
    )
    label_col = next(
        (c for c in df.columns if c in {"label", "class", "word", "gloss"}),
        df.columns[1],
    )

    # Determine split
    has_split = "split" in df.columns
    train_entries: List[Tuple[Path, str]] = []
    test_entries: List[Tuple[Path, str]] = []

    if has_split:
        for _, row in df.iterrows():
            vp = dataset_dir / str(row[path_col]).strip()
            lbl = str(row[label_col]).strip()
            if str(row["split"]).strip().lower() == "test":
                test_entries.append((vp, lbl))
            else:
                train_entries.append((vp, lbl))
    else:
        # Deterministic 80/20 split
        all_entries = [
            (dataset_dir / str(row[path_col]).strip(), str(row[label_col]).strip())
            for _, row in df.iterrows()
        ]
        np.random.seed(42)
        indices = np.random.permutation(len(all_entries))
        split_pt = int(0.8 * len(all_entries))
        for i in indices[:split_pt]:
            train_entries.append(all_entries[i])
        for i in indices[split_pt:]:
            test_entries.append(all_entries[i])

    return train_entries, test_entries


def _load_huggingface_dataset(
    dataset_dir: Path,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """Load INCLUDE-50 splits directly using Hugging Face datasets.

    Queries `ai4bharat/INCLUDE`, filtering for `include_50 == True`.
    Video paths are resolved relative to `dataset_dir`.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error(
            "The 'datasets' package is required for Hugging Face support. "
            "Install it via: pip install datasets"
        )
        sys.exit(1)

    logger.info("Fetching INCLUDE metadata from Hugging Face ('ai4bharat/INCLUDE')...")
    ds = load_dataset("ai4bharat/INCLUDE")

    train_ds = ds["train"].filter(lambda x: x["include_50"])
    val_ds = ds["val"].filter(lambda x: x["include_50"]) if "val" in ds else []
    test_ds = ds["test"].filter(lambda x: x["include_50"])

    train_entries: List[Tuple[Path, str]] = []
    # Combine train + val into training set (689 train + 77 val = 766 total)
    for row in train_ds:
        vp = dataset_dir / str(row["video_path"]).strip()
        train_entries.append((vp, str(row["label"]).strip()))
    for row in val_ds:
        vp = dataset_dir / str(row["video_path"]).strip()
        train_entries.append((vp, str(row["label"]).strip()))

    test_entries: List[Tuple[Path, str]] = []
    for row in test_ds:
        vp = dataset_dir / str(row["video_path"]).strip()
        test_entries.append((vp, str(row["label"]).strip()))

    logger.info(
        "Hugging Face INCLUDE-50 parsed: %d train clips, %d test clips",
        len(train_entries),
        len(test_entries),
    )
    return train_entries, test_entries


def load_manifest(
    dataset_dir: Path,
    use_hf: bool = False,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """Auto-detect manifest format or use Hugging Face, returning (train_entries, test_entries).

    Each entry is ``(video_path, label_string)``.
    """
    if use_hf:
        logger.info("Using Hugging Face ai4bharat/INCLUDE metadata directly")
        return _load_huggingface_dataset(dataset_dir)

    # Strategy 1: train_test_paths/ directory with CSVs
    csv_dir = dataset_dir / "train_test_paths"
    if csv_dir.is_dir():
        logger.info("Detected train_test_paths/ CSVs in %s", dataset_dir)
        return _load_train_test_csvs(dataset_dir)

    # Strategy 2: metadata CSV with include_50 column
    candidates = list(dataset_dir.glob("*.csv")) if dataset_dir.exists() else []
    for c in candidates:
        try:
            df_peek = pd.read_csv(c, nrows=3)
            cols = [col.strip().lower() for col in df_peek.columns]
            if "include_50" in cols or "include50" in cols:
                logger.info("Found metadata CSV with include_50: %s", c)
                return _load_metadata_csv(dataset_dir)
        except Exception:
            pass

    # Strategy 3: Automatic fallback to Hugging Face
    logger.info(
        "No local CSV manifest found in %s; falling back to Hugging Face 'ai4bharat/INCLUDE' metadata",
        dataset_dir,
    )
    return _load_huggingface_dataset(dataset_dir)


# ---------------------------------------------------------------------------
# Class mapping
# ---------------------------------------------------------------------------


def build_class_mapping(
    labels: List[str],
    output_path: Path,
) -> Dict[int, str]:
    """Create or extend class_mapping.json {index: label}, preserving existing IDs."""
    unique = sorted(set(labels))
    mapping: Dict[int, str] = {}
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            mapping = {int(k): str(v) for k, v in existing.items()}
        except Exception:
            mapping = {}

    existing_labels = set(mapping.values())
    next_idx = (max(mapping.keys()) + 1) if mapping else 0
    for lbl in unique:
        if lbl not in existing_labels:
            mapping[next_idx] = lbl
            existing_labels.add(lbl)
            next_idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2, ensure_ascii=False)

    logger.info("Class mapping (%d classes) saved to %s", len(mapping), output_path)
    return mapping


# ---------------------------------------------------------------------------
# Batch processing pipeline (single & multi-worker)
# ---------------------------------------------------------------------------

_WORKER_HOLISTIC = None


def _init_worker() -> None:
    """Initialize one MediaPipe Holistic instance per worker process."""
    global _WORKER_HOLISTIC
    _WORKER_HOLISTIC = _create_holistic()


def _process_single_clip(task: Tuple[Path, Path]) -> bool:
    """Worker function: extract landmarks from video_path and save to out_file."""
    video_path, out_file = task
    out_file.parent.mkdir(parents=True, exist_ok=True)
    features = extract_landmarks_from_video(video_path, _WORKER_HOLISTIC)
    np.save(str(out_file), features)
    return True


def process_split(
    entries: List[Tuple[Path, str]],
    label_to_idx: Dict[str, int],
    output_root: Path,
    split_name: str,
    workers: int = 1,
) -> None:
    """Extract landmarks for every video in a split and save .npy files."""
    if not entries:
        return

    existing_entries = [e for e in entries if e[0].exists()]
    if not existing_entries:
        logger.warning(
            "Split '%s': None of the %d video clips were found locally on disk at their paths. "
            "Skipping landmark extraction. Download clips to dataset_dir to process.",
            split_name,
            len(entries),
        )
        return

    _require_mediapipe()

    tasks: List[Tuple[Path, Path]] = []
    skipped = 0
    already_done = 0
    for video_path, label in entries:
        if label not in label_to_idx:
            skipped += 1
            continue
        if not video_path.exists():
            skipped += 1
            continue
        class_idx = label_to_idx[label]
        out_dir = output_root / split_name / str(class_idx)
        out_file = out_dir / (video_path.stem + ".npy")
        if out_file.exists():
            already_done += 1
            continue
        tasks.append((video_path, out_file))

    logger.info(
        "%s: %d to extract, %d already processed, %d skipped",
        split_name, len(tasks), already_done, skipped,
    )
    if not tasks:
        return

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futures = [pool.submit(_process_single_clip, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {split_name}", unit="clip"):
                fut.result()
    else:
        holistic = _create_holistic()
        try:
            for video_path, out_file in tqdm(tasks, desc=f"Processing {split_name}", unit="clip"):
                out_file.parent.mkdir(parents=True, exist_ok=True)
                features = extract_landmarks_from_video(video_path, holistic)
                np.save(str(out_file), features)
        finally:
            holistic.close()


def run_pipeline(
    dataset_dir: Path,
    output_root: Path,
    use_hf: bool = False,
    workers: int = 1,
) -> None:
    """Full INCLUDE preparation pipeline."""
    _require_mediapipe()

    logger.info("Loading manifest (dataset_dir=%s, use_hf=%s) …", dataset_dir, use_hf)
    train_entries, test_entries = load_manifest(dataset_dir, use_hf=use_hf)
    logger.info(
        "Manifest loaded: %d train clips, %d test clips",
        len(train_entries),
        len(test_entries),
    )

    # Collect all labels
    all_labels = [lbl for _, lbl in train_entries] + [lbl for _, lbl in test_entries]
    mapping_path = output_root / "class_mapping.json"
    mapping = build_class_mapping(all_labels, mapping_path)
    label_to_idx: Dict[str, int] = {v: k for k, v in mapping.items()}

    # Process both splits
    process_split(train_entries, label_to_idx, output_root, "train", workers=workers)
    process_split(test_entries, label_to_idx, output_root, "test", workers=workers)

    logger.info("Pipeline complete. Outputs in %s", output_root)


# ---------------------------------------------------------------------------
# Custom webcam recording mode
# ---------------------------------------------------------------------------


def record_custom(output_root: Path) -> None:
    """Interactive webcam recording: pick a class, record, extract, save."""
    _require_mediapipe()

    mapping_path = output_root / "class_mapping.json"
    if not mapping_path.exists():
        logger.error(
            "class_mapping.json not found at %s. "
            "Run the full pipeline first to generate the class mapping.",
            mapping_path,
        )
        sys.exit(1)

    with open(mapping_path, "r", encoding="utf-8") as fh:
        mapping: Dict[str, str] = json.load(fh)

    # Display available classes
    print("\n──── Available ISL Classes ────")
    for idx_str in sorted(mapping, key=lambda k: int(k)):
        print(f"  [{idx_str:>2}] {mapping[idx_str]}")
    print()

    choice = input("Enter class index to record (0-49): ").strip()
    if choice not in mapping:
        print(f"Invalid index: {choice}")
        sys.exit(1)

    class_idx = int(choice)
    class_label = mapping[choice]
    print(f"\nRecording for class {class_idx} ({class_label})")
    print("Press 's' to START recording, 'q' to STOP and save.\n")

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam (device 0).")
        sys.exit(1)

    recording = False
    raw_frames: List[np.ndarray] = []

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Draw MediaPipe overlay
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    bgr,
                    results.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                )
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    bgr,
                    results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                )
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    bgr,
                    results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                )

            # Status text
            status = "RECORDING" if recording else "Press 's' to start"
            colour = (0, 0, 255) if recording else (0, 255, 0)
            cv2.putText(
                bgr, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, colour, 2,
            )
            cv2.putText(
                bgr, f"Class: {class_label} ({class_idx})", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            if recording:
                cv2.putText(
                    bgr, f"Frames: {len(raw_frames)}", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            cv2.imshow("Record Custom Sample", bgr)

            if recording:
                vec = _landmarks_to_array(
                    results.pose_landmarks,
                    results.left_hand_landmarks,
                    results.right_hand_landmarks,
                )
                vec = _normalize_frame(vec)
                raw_frames.append(vec)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and not recording:
                recording = True
                raw_frames = []
                print("Recording started …")
            elif key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        holistic.close()

    if not raw_frames:
        print("No frames recorded. Exiting.")
        return

    stacked = np.stack(raw_frames, axis=0)
    features = _resample_or_pad(stacked, TARGET_FRAMES)

    out_dir = output_root / "train" / str(class_idx)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Avoid overwriting — append a counter
    existing = list(out_dir.glob("custom_*.npy"))
    next_id = len(existing)
    out_file = out_dir / f"custom_{next_id:04d}.npy"
    np.save(str(out_file), features)

    print(f"\nSaved {features.shape} array to {out_file}")
    print(f"  Recorded {len(raw_frames)} frames → resampled/padded to {TARGET_FRAMES}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="INCLUDE-50 ISL dataset preparation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Process full INCLUDE-50 dataset\n"
            "  python -m data_collection.prepare_include50 "
            "--dataset_dir data/raw/INCLUDE\n\n"
            "  # Record a custom webcam sample\n"
            "  python -m data_collection.prepare_include50 --record_custom\n"
        ),
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("data/raw/INCLUDE"),
        help="Root directory of the INCLUDE-50 dataset (default: data/raw/INCLUDE)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/processed"),
        help="Root directory for processed outputs (default: data/processed)",
    )
    parser.add_argument(
        "--use_hf",
        action="store_true",
        help="Fetch INCLUDE-50 metadata directly from Hugging Face ('ai4bharat/INCLUDE')",
    )
    parser.add_argument(
        "--record_custom",
        action="store_true",
        help="Open webcam to record a custom sign sample",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of parallel worker processes for extraction (default: 6)",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.record_custom:
        record_custom(args.output_dir)
    else:
        # If directory doesn't exist yet but user wants HF metadata or default
        if not args.dataset_dir.exists():
            if args.use_hf:
                logger.info(
                    "Dataset dir %s does not exist yet; will generate class_mapping.json from HF metadata.",
                    args.dataset_dir,
                )
            else:
                logger.warning(
                    "Dataset directory %s not found. Using Hugging Face 'ai4bharat/INCLUDE' metadata.",
                    args.dataset_dir,
                )
                args.use_hf = True
        run_pipeline(args.dataset_dir, args.output_dir, use_hf=args.use_hf, workers=args.workers)


if __name__ == "__main__":
    main()
