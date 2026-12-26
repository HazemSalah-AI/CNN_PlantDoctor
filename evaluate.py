"""Evaluate a checkpoint on one stratified PlantVillage partition."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from inference import CHECKPOINT_PATH, DEVICE, load_model


@torch.inference_mode()
def evaluate(model, loader):
    actual, predicted = [], []
    loss = 0.0
    for images, labels in loader:
        logits = model(images.to(DEVICE)).cpu()
        loss += torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        actual.extend(labels.tolist())
        predicted.extend(logits.argmax(dim=1).tolist())
    indices = list(range(len(model.class_names)))
    print(f"Cross-entropy {loss / len(actual):.6f}")
    print(
        classification_report(
            actual,
            predicted,
            labels=indices,
            target_names=model.class_names,
            digits=5,
            zero_division=0,
        )
    )
    matrix = confusion_matrix(actual, predicted, labels=indices)
    print("Confusion matrix (actual rows, predicted columns in report order)")
    print(matrix)
    print(f"Correct {matrix.trace()} / {matrix.sum()}")


def exclude_overlaps(loader, reference_frames):
    """Remove byte-identical files seen in earlier splits or earlier in this split."""

    def digest(path):
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").digest()

    seen = Counter(digest(p) for df in reference_frames for p in df["image_path"])
    unique = []
    for i, path in enumerate(loader.dataset.dataframe["image_path"]):
        key = digest(path)
        if key not in seen:
            unique.append(i)
        seen[key] += 1
    print(
        "Duplicate groups across scanned partitions", sum(v > 1 for v in seen.values())
    )
    print("Excluded images", len(loader.dataset) - len(unique))
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(loader.dataset, unique), batch_size=loader.batch_size
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument(
        "--exclude-overlaps",
        action="store_true",
        help="Filter exact duplicates using SHA-256 before scoring.",
    )
    args = parser.parse_args()
    from data_pipeline import class_names, test_loader, train_df, val_df, val_loader

    model = load_model(args.checkpoint)
    if tuple(class_names) != model.class_names:
        raise ValueError(
            "Dataset folder labels must match the checkpoint in name and order."
        )
    print(f"Evaluating {args.split}")
    loader = val_loader if args.split == "val" else test_loader
    if args.exclude_overlaps:
        loader = exclude_overlaps(
            loader, [train_df] if args.split == "val" else [train_df, val_df]
        )
    evaluate(model, loader)


if __name__ == "__main__":
    main()
