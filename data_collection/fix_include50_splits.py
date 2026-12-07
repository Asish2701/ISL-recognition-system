#!/usr/bin/env python3
"""Repair INCLUDE manifests and create deterministic stratified splits for all classes."""

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "INCLUDE_50"
MAPPING_PATH = PROJECT_ROOT / "data" / "processed" / "class_mapping.json"
SPLIT_DIR = DATASET_DIR / "train_test_paths"
VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv"}
SEED = 42


def _read_existing_splits() -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    """Read existing train/test assignments per label to preserve prior splits."""
    existing_train: dict[str, list[tuple[str, str]]] = defaultdict(list)
    existing_test: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split_name, bucket in (("train", existing_train), ("test", existing_test)):
        csv_path = SPLIT_DIR / f"{split_name}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                vp = row["video_path"].strip()
                lbl = row["label"].strip()
                if (DATASET_DIR / vp).exists():
                    bucket[lbl].append((vp, lbl))
    return existing_train, existing_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified train/test CSVs for INCLUDE")
    parser.add_argument("--all_classes", action="store_true", help="Include all subclasses found on disk")
    args = parser.parse_args()

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for video in sorted(DATASET_DIR.rglob("*")):
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        rel_parts = video.relative_to(DATASET_DIR).parts
        # Expect strictly <Category>/<WordLabel>/<VideoFile> (skip nested Extra/ subfolders)
        if len(rel_parts) != 3 or rel_parts[0] == "train_test_paths":
            continue
        label = rel_parts[1]
        relative_path = video.relative_to(DATASET_DIR).as_posix()
        grouped[label].append((relative_path, label))

    if args.all_classes or not MAPPING_PATH.exists():
        selected_labels = set(grouped.keys())
    else:
        mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        selected_labels = set(mapping.values())

    missing = sorted(selected_labels - set(grouped))
    if missing:
        raise RuntimeError(f"Selected classes missing raw folders: {missing}")

    existing_train, existing_test = _read_existing_splits()

    rng = random.Random(SEED)
    train_rows: list[tuple[str, str]] = []
    test_rows: list[tuple[str, str]] = []

    for label in sorted(selected_labels):
        if label in existing_train and label in existing_test:
            train_rows.extend(existing_train[label])
            test_rows.extend(existing_test[label])
            continue
        rows = list(grouped[label])
        rng.shuffle(rows)
        test_count = max(1, round(len(rows) * 0.20))
        test_rows.extend(rows[:test_count])
        train_rows.extend(rows[test_count:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    for split_name, rows in (("train", train_rows), ("test", test_rows)):
        source = SPLIT_DIR / f"{split_name}.csv"
        if source.exists():
            shutil.copy2(source, source.with_suffix(".csv.bak"))
        with source.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["video_path", "label"])
            writer.writerows(rows)

    print(
        f"Rebuilt manifests: {len(train_rows)} train, "
        f"{len(test_rows)} test, {len(selected_labels)} classes"
    )


if __name__ == "__main__":
    main()
