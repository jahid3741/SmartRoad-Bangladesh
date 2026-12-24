"""Standalone evaluation script for SmartRoad Bangladesh models.

Examples:
    python evaluate.py
    python evaluate.py --test_dir data/new_test_images --output_dir outputs/new_test
    python evaluate.py --models cnn --device cpu
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

from models import (
    CLASS_NAMES,
    get_model_size_mb,
    get_transforms,
    load_checkpoint,
)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class CanonicalImageFolderDataset(Dataset):
    """Loads images from <root>/<class_name>/* using canonical CLASS_NAMES indices.

    Unlike torchvision.datasets.ImageFolder, this safely handles subsets that
    contain only a few of the 5 class folders (such as data/new_test_images/).
    """

    def __init__(self, root_dir: str, class_names: List[str], transform=None) -> None:
        self.root_dir = root_dir
        self.class_names = class_names
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Test directory does not exist: {root_dir}")

        for entry in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, entry)
            if not os.path.isdir(class_dir):
                continue
            if entry not in self.class_to_idx:
                print(f"[Warning] Skipping unrecognized class folder: {entry}")
                continue
            label_idx = self.class_to_idx[entry]
            for dirpath, _, filenames in os.walk(class_dir):
                for fname in sorted(filenames):
                    if fname.lower().endswith(SUPPORTED_EXTENSIONS):
                        self.samples.append((os.path.join(dirpath, fname), label_idx))

        if not self.samples:
            raise ValueError(
                f"No supported images found in '{root_dir}'. "
                f"Place images inside class subfolders: {class_names}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label


def evaluate_model(
    model_key: str,
    display_name: str,
    checkpoint_path: str,
    test_dir: str,
    batch_size: int,
    device: torch.device,
    output_dir: str,
) -> Dict[str, object]:
    """Run evaluation for one model and save confusion matrix + classification report."""
    model, class_names = load_checkpoint(model_key, checkpoint_path, device=device)
    transform = get_transforms(model_key, is_train=False)
    dataset = CanonicalImageFolderDataset(test_dir, class_names, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Warm up before timing inference
    with torch.no_grad():
        dummy_batch, _ = next(iter(loader))
        _ = model(dummy_batch[:1].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    y_true: List[int] = []
    y_pred: List[int] = []
    total_time_s = 0.0
    total_images = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time_s += time.perf_counter() - start

            total_images += images.size(0)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    avg_infer_ms = (total_time_s / max(total_images, 1)) * 1000.0
    size_mb = get_model_size_mb(checkpoint_path)

    all_label_indices = list(range(len(class_names)))
    report_text = classification_report(
        y_true,
        y_pred,
        labels=all_label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print(f"\n{'=' * 65}")
    print(f"{display_name} — Per-Class Classification Report ({total_images} images)")
    print(f"{'=' * 65}")
    print(report_text)

    report_path = os.path.join(output_dir, f"{model_key}_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{display_name} Classification Report\n")
        f.write(f"Test Directory: {test_dir}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Total Images: {total_images}\n\n")
        f.write(report_text)

    cm = confusion_matrix(y_true, y_pred, labels=all_label_indices)
    cm_path = os.path.join(output_dir, f"{model_key}_confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, f"{display_name} Confusion Matrix", cm_path)

    return {
        "Model": display_name,
        "Key": model_key,
        "Images": total_images,
        "Accuracy": round(acc, 4),
        "Macro Precision": round(macro_p, 4),
        "Macro Recall": round(macro_r, 4),
        "Macro F1": round(macro_f1, 4),
        "Weighted Precision": round(weighted_p, 4),
        "Weighted Recall": round(weighted_r, 4),
        "Weighted F1": round(weighted_f1, 4),
        "Model Size (MB)": round(size_mb, 2),
        "Avg Inference (ms/img)": round(avg_infer_ms, 3),
        "Device": str(device),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Save a crisp heatmap confusion matrix image."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_model_comparison(df: pd.DataFrame, save_path: str) -> None:
    """Save side-by-side comparison bar chart for evaluated models."""
    metrics = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1",
    ]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(df), 1)

    plt.figure(figsize=(11, 5.5))
    colors = ["#455A64", "#1E88E5"]
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] * 100.0 for m in metrics]
        offset = (i - (len(df) - 1) / 2.0) * width
        bars = plt.bar(
            x + offset,
            values,
            width=width,
            label=row["Model"],
            color=colors[i % len(colors)],
        )
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.title("SmartRoad Bangladesh — Model Comparison", fontsize=13, fontweight="bold")
    plt.ylabel("Score (%)", fontsize=11)
    plt.ylim(0, 108)
    plt.xticks(x, metrics, rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SmartRoad Bangladesh ANN and Attention CNN models."
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="data/BDRoad-Sense/test",
        help="Path to test folder containing class subfolders (default: data/BDRoad-Sense/test).",
    )
    parser.add_argument(
        "--ann_path",
        type=str,
        default="models/ann_model.pth",
        help="Path to ANN checkpoint (default: models/ann_model.pth).",
    )
    parser.add_argument(
        "--cnn_path",
        type=str,
        default="models/cnn_model.pth",
        help="Path to Attention CNN checkpoint (default: models/cnn_model.pth).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to save metrics CSV, reports, and plots (default: outputs).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation (default: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to evaluate on (default: auto).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="both",
        choices=["ann", "cnn", "both"],
        help="Which model(s) to evaluate (default: both).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")
    print(f"Test directory: {args.test_dir}")
    print(f"Output directory: {args.output_dir}")

    targets: List[Tuple[str, str, str]] = []
    if args.models in ("ann", "both"):
        if os.path.isfile(args.ann_path):
            targets.append(("ann", "RoadANN (Baseline)", args.ann_path))
        else:
            print(f"[Skip] ANN checkpoint not found at '{args.ann_path}'.")
    if args.models in ("cnn", "both"):
        if os.path.isfile(args.cnn_path):
            targets.append(("cnn", "RoadAttentionCNN (ResNet18+SE)", args.cnn_path))
        else:
            print(f"[Skip] CNN checkpoint not found at '{args.cnn_path}'.")

    if not targets:
        raise FileNotFoundError(
            "No trained model checkpoints found. Place 'ann_model.pth' and/or "
            "'cnn_model.pth' inside models/ (or pass --ann_path / --cnn_path)."
        )

    results: List[Dict[str, object]] = []
    for key, display_name, ckpt_path in targets:
        metrics = evaluate_model(
            model_key=key,
            display_name=display_name,
            checkpoint_path=ckpt_path,
            test_dir=args.test_dir,
            batch_size=args.batch_size,
            device=device,
            output_dir=args.output_dir,
        )
        results.append(metrics)

    summary_df = pd.DataFrame(results).drop(columns=["Key"])
    summary_csv = os.path.join(args.output_dir, "evaluation_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print(f"\n{'=' * 65}")
    print("Head-to-Head Summary")
    print(f"{'=' * 65}")
    print(summary_df.to_string(index=False))

    comparison_path = os.path.join(args.output_dir, "model_comparison.png")
    plot_model_comparison(summary_df, comparison_path)

    print(f"\nSaved summary CSV: {summary_csv}")
    print(f"Saved comparison chart: {comparison_path}")


if __name__ == "__main__":
    main()
