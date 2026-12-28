"""
Train a CNN for WiFi CSI spectrogram classification.

Supports:
  - Binary presence detection (present vs. empty)
  - Multi-class presence detection (which room)
  - Activity recognition (none, walking, walking+arm-waving)

Usage:
    # Binary through-wall presence detection (recommended first step)
    python train_model.py --dataset DP_NLOS --binary --epochs 100

    # Multi-class presence detection
    python train_model.py --dataset DP_NLOS --epochs 100

    # Activity recognition through walls
    python train_model.py --dataset DA_NLOS --epochs 100

    # Evaluate a saved model
    python train_model.py --dataset DP_NLOS --binary --evaluate models/best_model.pt
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CSISpectrogramDataset(Dataset):
    """Loads CSI amplitude spectrogram PNGs with labels from the Zenodo dataset."""

    def __init__(self, dataset_dir, split="train", binary=False, augment=False):
        self.dataset_dir = dataset_dir
        self.binary = binary
        self.augment = augment and split == "train"
        self.samples = []

        label_file = os.path.join(dataset_dir, f"{split}Labels.csv")
        with open(label_file) as f:
            for row in csv.reader(f):
                idx, label = int(row[0]), int(row[1])
                if binary:
                    label = 0 if label == 0 else 1
                self.samples.append((f"{idx}.png", label))

        # Load normalization stats
        mean_std_path = os.path.join(dataset_dir, "meanStd.csv")
        with open(mean_std_path) as f:
            lines = f.read().strip().split("\n")
        self.ds_mean = float(lines[0])
        self.ds_std = float(lines[1])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        filename, label = self.samples[i]
        img = np.array(Image.open(os.path.join(self.dataset_dir, filename)),
                       dtype=np.float32) / 255.0

        # Normalize using dataset statistics
        img = (img - self.ds_mean) / self.ds_std

        if self.augment:
            img = self._apply_augmentation(img)

        # Shape: (1, H, W) — single channel
        tensor = torch.from_numpy(img).unsqueeze(0)
        return tensor, label

    def _apply_augmentation(self, img):
        # Random horizontal flip (time reversal)
        if np.random.random() < 0.5:
            img = img[:, ::-1].copy()

        # Random time shift (circular roll along time axis)
        shift = np.random.randint(-20, 21)
        img = np.roll(img, shift, axis=1)

        # Additive Gaussian noise
        if np.random.random() < 0.5:
            noise = np.random.normal(0, 0.1, img.shape).astype(np.float32)
            img = img + noise

        # Random frequency masking (zero out a band of subcarriers)
        if np.random.random() < 0.3:
            n_sub = img.shape[0]
            mask_width = np.random.randint(1, max(2, n_sub // 8))
            start = np.random.randint(0, n_sub - mask_width)
            img[start:start + mask_width, :] = 0.0

        # Random time masking (zero out a time segment)
        if np.random.random() < 0.3:
            n_time = img.shape[1]
            mask_width = np.random.randint(1, max(2, n_time // 10))
            start = np.random.randint(0, n_time - mask_width)
            img[:, start:start + mask_width] = 0.0

        return img


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CSINet(nn.Module):
    """
    Compact CNN for 52x400 grayscale CSI spectrograms.
    Kept small to avoid overfitting on ~300 training samples.
    """

    def __init__(self, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # -> 16 x 26 x 200

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # -> 32 x 13 x 100

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # -> 64 x 6 x 50

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),               # -> 128 x 1 x 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X = X.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X = X.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def print_confusion_matrix(labels, preds, class_names):
    from sklearn.metrics import confusion_matrix, classification_report
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))
    print("Confusion Matrix:")
    cm = confusion_matrix(labels, preds)
    # Header
    header = "         " + "".join(f"{name[:8]:>9s}" for name in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = f"{class_names[i][:8]:>8s} " + "".join(f"{v:9d}" for v in row)
        print(row_str)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DATASET_CLASSES = {
    "DP_LOS":  {0: "Empty", 1: "Room 1", 2: "Room 2", 3: "Room 3", 4: "Room 4", 5: "Room 5"},
    "DP_NLOS": {0: "Empty", 1: "Room 1", 2: "Room 2", 3: "Room 3", 4: "Room 4", 5: "Room 5"},
    "DA_LOS":  {0: "No Activity", 1: "Walking", 2: "Walk+Wave"},
    "DA_NLOS": {0: "No Activity", 1: "Walking", 2: "Walk+Wave"},
}


def main():
    parser = argparse.ArgumentParser(description="Train CSI presence/activity detection model")
    parser.add_argument("--dataset", default="DP_NLOS",
                        choices=list(DATASET_CLASSES.keys()))
    parser.add_argument("--binary", action="store_true",
                        help="Collapse to binary classification (present vs. empty)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable data augmentation")
    parser.add_argument("--evaluate", type=str, default=None,
                        help="Path to saved model to evaluate (skip training)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    ds_path = os.path.join(DATA_DIR, args.dataset)
    if not os.path.isdir(ds_path):
        print(f"Error: {ds_path} not found", file=sys.stderr)
        sys.exit(1)

    # Determine classes
    if args.binary:
        class_names = ["Empty", "Present"]
        n_classes = 2
    else:
        class_names = list(DATASET_CLASSES[args.dataset].values())
        n_classes = len(class_names)

    print(f"Dataset: {args.dataset}")
    print(f"Classes ({n_classes}): {class_names}")
    print(f"Binary mode: {args.binary}")
    print()

    # Data loaders
    augment = not args.no_augment
    train_set = CSISpectrogramDataset(ds_path, "train", binary=args.binary, augment=augment)
    val_set = CSISpectrogramDataset(ds_path, "validation", binary=args.binary)
    test_set = CSISpectrogramDataset(ds_path, "test", binary=args.binary)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=0)

    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

    # Print class distribution in training set
    train_labels = [s[1] for s in train_set.samples]
    classes_u, counts = np.unique(train_labels, return_counts=True)
    for c, n in zip(classes_u, counts):
        print(f"  Class {c} ({class_names[c]}): {n} samples")
    print()

    # Model
    model = CSINet(n_classes=n_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Use class weights to handle imbalanced classes
    weights = 1.0 / torch.tensor(counts, dtype=torch.float32)
    weights = weights / weights.sum() * len(weights)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    os.makedirs(MODEL_DIR, exist_ok=True)

    if args.evaluate:
        # Evaluate only
        model.load_state_dict(torch.load(args.evaluate, map_location=device, weights_only=True))
        test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
        print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
        print_confusion_matrix(labels, preds, class_names)
        return

    # Training
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                      patience=7, factor=0.5,
                                                      min_lr=1e-6)

    best_val_acc = 0.0
    epochs_without_improvement = 0
    model_path = os.path.join(MODEL_DIR, f"best_{args.dataset}{'_binary' if args.binary else ''}.pt")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n{'Epoch':>6s} | {'Train Loss':>10s} | {'Train Acc':>9s} | {'Val Loss':>10s} | {'Val Acc':>9s} | {'LR':>10s}")
    print("-" * 72)

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        marker = ""

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            epochs_without_improvement = 0
            marker = " *"
        else:
            epochs_without_improvement += 1

        print(f"{epoch:6d} | {train_loss:10.4f} | {train_acc:8.4f} | {val_loss:10.4f} | {val_acc:8.4f} | {current_lr:10.6f}{marker}")

        if epochs_without_improvement >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s")
    print(f"Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")
    print(f"Model saved to: {model_path}")

    # Final test evaluation
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print_confusion_matrix(labels, preds, class_names)

    # Save training history
    history_path = os.path.join(MODEL_DIR, f"history_{args.dataset}{'_binary' if args.binary else ''}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    # Plot training curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(history["train_loss"], label="Train")
        ax1.plot(history["val_loss"], label="Validation")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(history["train_acc"], label="Train")
        ax2.plot(history["val_acc"], label="Validation")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.suptitle(f"{args.dataset} {'(Binary)' if args.binary else ''} — Test Acc: {test_acc:.1%}",
                     fontweight="bold")
        plt.tight_layout()
        plot_path = os.path.join(MODEL_DIR, f"curves_{args.dataset}{'_binary' if args.binary else ''}.png")
        plt.savefig(plot_path, dpi=150)
        print(f"Training curves saved to: {plot_path}")
    except Exception as e:
        print(f"Could not save plots: {e}")


if __name__ == "__main__":
    main()
