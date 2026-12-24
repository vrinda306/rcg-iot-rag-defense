"""Train dataset-specific DistilBERT KB-text surrogate models."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.classifier.distilbert_surrogate import train_and_evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Train DistilBERT surrogate classifiers."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ciciot2023", "edgeiiotset", "both"],
    )

    parser.add_argument("--epochs", type=int, default=3)

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    datasets = (
        ["ciciot2023", "edgeiiotset"]
        if args.dataset == "both"
        else [args.dataset]
    )

    for dataset in datasets:
        train_and_evaluate(dataset, epochs=args.epochs)


if __name__ == "__main__":
    main()