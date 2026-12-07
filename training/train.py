"""
Training pipeline for the ISL Sequence Classifier.

Usage:
    python training/train.py --data_dir data/processed --epochs 100 --batch_size 32

Loads .npy keypoint sequences from data/processed/{train,test}/<class_idx>/*.npy,
trains a BiLSTM + temporal-attention model, and saves the best checkpoint.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Allow running from project root:  python training/train.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.sequence_model import get_model  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════

class ISLDataset(Dataset):
    """
    Loads pre-extracted .npy keypoint files organised as:
        <data_dir>/<split>/<class_idx>/*.npy

    Each .npy has shape [30, 258].
    Spatial augmentations are applied on-the-fly for the **train** split.
    """

    # Landmark index ranges within the 258-feature vector:
    #   0–131   : pose (33 × 4)
    #   132–194 : left hand (21 × 3)
    #   195–257 : right hand (21 × 3)
    LEFT_HAND_SLICE = slice(132, 195)
    RIGHT_HAND_SLICE = slice(195, 258)

    def __init__(self, data_dir: Path, split: str = "train", augment: bool = False):
        super().__init__()
        self.augment = augment
        self.samples: list[tuple[Path, int]] = []

        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_idx = int(class_dir.name)
            for npy_path in sorted(class_dir.glob("*.npy")):
                self.samples.append((npy_path, class_idx))

        log.info(
            "Loaded %d samples from %s (augment=%s)",
            len(self.samples), split_dir, augment,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        seq = np.load(path).astype(np.float32)  # [30, 258]

        if self.augment:
            seq = self._apply_augmentations(seq)

        return torch.from_numpy(seq), label

    # ---- augmentations (train only) ----

    def _apply_augmentations(self, seq: np.ndarray) -> np.ndarray:
        seq = seq.copy()

        # Jitter coordinates only; visibility values must remain in [0, 1].
        pose_coord = np.arange(0, 132, 4)[:, None]
        pose_coords = (pose_coord + np.array([0, 1, 2], dtype=np.int64)).reshape(-1)
        seq[:, pose_coords] += np.random.normal(0.0, 0.01, size=(30, len(pose_coords))).astype(np.float32)

        for start in (132, 195):
            indices = np.arange(start, start + 63, 3)[:, None]
            hand_coords = (indices + np.array([0, 1, 2], dtype=np.int64)).reshape(-1)
            seq[:, hand_coords] += np.random.normal(0.0, 0.01, size=(30, len(hand_coords))).astype(np.float32)

        # Scale coordinates only (not visibility).
        scale = np.random.uniform(0.9, 1.1)
        for start in range(0, 132, 4):
            seq[:, start:start + 3] *= scale
        seq[:, 132:258] *= scale

        if np.random.rand() < 0.5:
            seq = self._horizontal_mirror(seq)

        return seq

    @staticmethod
    def _horizontal_mirror(seq: np.ndarray) -> np.ndarray:
        """
        Mirror by negating x-coordinates and swapping left/right hand landmarks.

        Coordinate layout per frame (258 features):
            Pose:  33 landmarks × (x, y, z, vis) → indices 0–131
                   x at 0, 4, 8, … (every 4th starting at 0)
            Hands: 21 landmarks × (x, y, z)      → indices 132–257
                   x at 132, 135, 138, … (every 3rd)
        """
        mirrored = seq.copy()

        # Negate pose x-coordinates (stride 4 starting at 0)
        mirrored[:, 0:132:4] *= -1

        # Negate hand x-coordinates (stride 3)
        mirrored[:, 132:258:3] *= -1

        # Swap left-hand ↔ right-hand blocks
        left = mirrored[:, ISLDataset.LEFT_HAND_SLICE].copy()
        mirrored[:, ISLDataset.LEFT_HAND_SLICE] = mirrored[:, ISLDataset.RIGHT_HAND_SLICE]
        mirrored[:, ISLDataset.RIGHT_HAND_SLICE] = left

        return mirrored


# ═══════════════════════════════════════════════════════════════════════════
# Accuracy helpers
# ═══════════════════════════════════════════════════════════════════════════

def topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1, 5)):
    """Compute top-k accuracy for the given k values."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            results.append(correct_k.item() / batch_size * 100.0)
        return results  # [top1%, top5%]


# ═══════════════════════════════════════════════════════════════════════════
# Training / evaluation loops
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch; returns (avg_loss, top1_acc)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for sequences, labels in tqdm(loader, desc="  train", leave=False):
        sequences = sequences.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(sequences)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        _, preds = logits.max(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    acc = correct / total * 100.0
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate; returns (avg_loss, top1_acc, top5_acc)."""
    model.eval()
    running_loss = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    total = 0

    for sequences, labels in tqdm(loader, desc="  eval ", leave=False):
        sequences = sequences.to(device)
        labels = labels.to(device)

        logits = model(sequences)
        loss = criterion(logits, labels)

        running_loss += loss.item() * labels.size(0)
        t1, t5 = topk_accuracy(logits, labels, topk=(1, 5))
        top1_sum += t1 * labels.size(0) / 100.0
        top5_sum += t5 * labels.size(0) / 100.0
        total += labels.size(0)

    avg_loss = running_loss / total
    top1 = top1_sum / total * 100.0
    top5 = top5_sum / total * 100.0
    return avg_loss, top1, top5


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ISL Sequence Classifier")
    parser.add_argument("--data_dir", type=str, default="data/processed",
                        help="Root of processed data (contains train/ and test/ subdirs)")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience")
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    data_dir = Path(args.data_dir).resolve()
    checkpoint_path = PROJECT_ROOT / "models" / "best_isl_include50.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load class mapping ────────────────────────────────────────────────
    class_mapping_path = data_dir / "class_mapping.json"
    if class_mapping_path.exists():
        with open(class_mapping_path, "r", encoding="utf-8") as f:
            class_mapping = json.load(f)
        num_classes = len(class_mapping)
        log.info("Loaded class mapping with %d classes", num_classes)
    else:
        # Infer from train directory structure
        train_dir = data_dir / "train"
        num_classes = len([d for d in train_dir.iterdir() if d.is_dir()])
        class_mapping = {str(i): str(i) for i in range(num_classes)}
        log.warning(
            "class_mapping.json not found — inferred %d classes from %s",
            num_classes, train_dir,
        )

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    # ── Datasets & loaders ────────────────────────────────────────────────
    train_ds = ISLDataset(data_dir, split="train", augment=True)
    test_ds = ISLDataset(data_dir, split="test", augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = get_model(num_classes=num_classes).to(device)
    log.info("Model parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}")

    # ── Optimiser, loss, scheduler ────────────────────────────────────────
    class_counts = np.bincount(
        [label for _, label in train_ds.samples], minlength=num_classes
    ).astype(np.float32)
    class_weights = float(class_counts.mean()) / np.maximum(class_counts, 1.0)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training loop with early stopping ─────────────────────────────────
    best_top1 = 0.0
    epochs_no_improve = 0

    log.info("Starting training for up to %d epochs (patience=%d)", args.epochs, args.patience)

    for epoch in range(1, args.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        log.info("Epoch %d/%d  (lr=%.2e)", epoch, args.epochs, lr_now)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_top1, test_top5 = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        log.info(
            "  train_loss=%.4f  train_acc=%.2f%%  |  "
            "test_loss=%.4f  test_top1=%.2f%%  test_top5=%.2f%%",
            train_loss, train_acc, test_loss, test_top1, test_top5,
        )

        # ── Checkpoint best model ────────────────────────────────────────
        if test_top1 > best_top1:
            best_top1 = test_top1
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_mapping": class_mapping,
                    "config": {
                        "input_size": model.input_size,
                        "hidden_size": model.hidden_size,
                        "num_classes": model.num_classes,
                        "num_layers": model.num_layers,
                        "dropout": 0.4,
                    },
                    "epoch": epoch,
                    "best_top1": best_top1,
                },
                checkpoint_path,
            )
            log.info("  ✓ Saved best model (top1=%.2f%%) → %s", best_top1, checkpoint_path)
        else:
            epochs_no_improve += 1
            log.info("  No improvement for %d epoch(s)", epochs_no_improve)

        # ── Early stopping ───────────────────────────────────────────────
        if epochs_no_improve >= args.patience:
            log.info("Early stopping triggered after %d epochs without improvement.", args.patience)
            break

    log.info("Training complete. Best test top-1 accuracy: %.2f%%", best_top1)
    log.info("Checkpoint: %s", checkpoint_path)


if __name__ == "__main__":
    main()
