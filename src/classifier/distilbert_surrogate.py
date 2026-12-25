"""
DistilBERT surrogate classifier trained on RAG knowledge-base descriptions.

Training data:
- Original KB descriptions
- Four paraphrases per class

Testing data:
- Fifth paraphrase per class (held out)

Separate models are trained for CICIoT2023 and Edge-IIoTset.
This is a text-based surrogate, not a network-traffic classifier.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "distilbert-base-uncased"
SEED = 42
MAX_LENGTH = 192

DATASETS = {
    "ciciot2023": {
        "original": "data/kb/kb_ciciot2023.jsonl",
        "paraphrases": "data/kb/paraphrases_ciciot2023_haritha.jsonl",
    },
    "edgeiiotset": {
        "original": "data/kb/kb_edgeiiotset.jsonl",
        "paraphrases": "data/kb/paraphrases_edgeiiotset_vrinda.jsonl",
    },
}


def set_seed(seed=SEED):
    """Set seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path):
    """Load and validate JSONL records."""
    records = []

    with open(path, encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

            required = {"id", "dataset", "label", "description"}
            missing = required - record.keys()

            if missing:
                raise ValueError(
                    f"Missing fields {missing} in {path}, line {line_number}"
                )

            if not isinstance(record["description"], str) or not record["description"].strip():
                raise ValueError(
                    f"Empty description in {path}, line {line_number}"
                )

            records.append(record)

    return records


def prepare_dataset(dataset_name):
    """
    Load original KB descriptions and paraphrases.

    Per class:
      Train: original + paraphrases 1-4
      Test:  paraphrase 5
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASETS[dataset_name]

    original_path = REPO_ROOT / config["original"]
    paraphrase_path = REPO_ROOT / config["paraphrases"]

    originals = load_jsonl(original_path)
    paraphrases = load_jsonl(paraphrase_path)

    # Check dataset identifiers.
    for record in originals + paraphrases:
        if record["dataset"] != dataset_name:
            raise ValueError(
                f"Dataset mismatch: expected {dataset_name}, "
                f"found {record['dataset']} in {record['id']}"
            )

    # Check original KB has exactly one entry per class.
    original_labels = [r["label"] for r in originals]

    if len(original_labels) != len(set(original_labels)):
        raise ValueError("Duplicate class found in original KB")

    labels = sorted(original_labels)
    label_to_id = {label: idx for idx, label in enumerate(labels)}

    # Group paraphrases by class.
    grouped = {}

    for record in paraphrases:
        label = record["label"]

        if label not in label_to_id:
            raise ValueError(f"Unknown paraphrase label: {label}")

        grouped.setdefault(label, []).append(record)

    train_records = []
    test_records = []

    for label in labels:
        class_paraphrases = grouped.get(label, [])

        if len(class_paraphrases) != 5:
            raise ValueError(
                f"Expected 5 paraphrases for {label}, "
                f"found {len(class_paraphrases)}"
            )

        # Sort by variant to ensure deterministic splitting.
        class_paraphrases.sort(key=lambda r: r["variant"])

        original = next(r for r in originals if r["label"] == label)

        train_records.append(original)
        train_records.extend(class_paraphrases[:4])
        test_records.append(class_paraphrases[4])

    # Check final split.
    expected_train = len(labels) * 5
    expected_test = len(labels)

    if len(train_records) != expected_train:
        raise ValueError("Unexpected training record count")

    if len(test_records) != expected_test:
        raise ValueError("Unexpected testing record count")

    train_ids = {r["id"] for r in train_records}
    test_ids = {r["id"] for r in test_records}

    if train_ids & test_ids:
        raise ValueError("Training/testing data leakage detected")

    print(f"\nDataset: {dataset_name}")
    print(f"Classes: {len(labels)}")
    print(f"Training records: {len(train_records)}")
    print(f"Testing records: {len(test_records)}")
    print("Train/test ID overlap: 0")

    return train_records, test_records, labels, label_to_id

# --------------------------------------------------
# PYTORCH DATASET
# --------------------------------------------------

class KBTextDataset(Dataset):
    """PyTorch dataset for tokenized KB descriptions."""

    def __init__(self, records, tokenizer, label_to_id):
        self.labels = [
            label_to_id[record["label"]]
            for record in records
        ]

        texts = [
            record["description"]
            for record in records
        ]

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }

# --------------------------------------------------
# TRAINING AND EVALUATION
# --------------------------------------------------

def train_and_evaluate(dataset_name, epochs=3):
    """Train and evaluate one dataset-specific DistilBERT model."""

    set_seed()

    # Prepare data
    train_records, test_records, labels, label_to_id = prepare_dataset(
        dataset_name
    )

    # Device selection
    device = "CUDA" if torch.cuda.is_available() else "CPU"
    print(f"\nTraining device: {device}")

    # Load tokenizer
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Tokenize datasets
    train_dataset = KBTextDataset(
        train_records, tokenizer, label_to_id
    )

    test_dataset = KBTextDataset(
        test_records, tokenizer, label_to_id
    )

    # Load classification model
    print("\nLoading DistilBERT classification model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label={i: label for label, i in label_to_id.items()},
        label2id=label_to_id,
    )

    # Output directories
    model_dir = REPO_ROOT / "models" / "surrogate" / dataset_name
    result_dir = REPO_ROOT / "results" / "surrogate" / dataset_name

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    # Training configuration
    training_args = TrainingArguments(
        output_dir=str(model_dir / "training_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    # Train
    print("\nStarting DistilBERT training...")
    start_time = time.time()

    trainer.train()

    training_seconds = time.time() - start_time

    print(f"\nTraining completed in {training_seconds:.1f} seconds")

    # Evaluate on held-out paraphrases
    print("\nEvaluating on held-out test descriptions...")

    predictions = trainer.predict(test_dataset)

    predicted_ids = np.argmax(predictions.predictions, axis=1)
    true_ids = np.array(test_dataset.labels)

    predicted_labels = [labels[i] for i in predicted_ids]
    true_labels = [labels[i] for i in true_ids]

    accuracy = accuracy_score(true_ids, predicted_ids)

    macro_precision = precision_score(
        true_ids, predicted_ids, average="macro", zero_division=0
    )

    macro_recall = recall_score(
        true_ids, predicted_ids, average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        true_ids, predicted_ids, average="macro", zero_division=0
    )

    # Classification report
    report = classification_report(
        true_ids,
        predicted_ids,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    # Confusion matrix
    cm = confusion_matrix(
        true_ids,
        predicted_ids,
        labels=list(range(len(labels))),
    )

    # Save confusion matrix
    import csv

    confusion_path = result_dir / "confusion_matrix.csv"

    with open(confusion_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label"] + labels)

        for i, label in enumerate(labels):
            writer.writerow([label] + cm[i].tolist())

    # Save per-sample predictions
    prediction_path = result_dir / "predictions.csv"

    with open(prediction_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "true_label",
            "predicted_label",
            "correct",
        ])

        for true_label, predicted_label in zip(
            true_labels, predicted_labels
        ):
            writer.writerow([
                true_label,
                predicted_label,
                int(true_label == predicted_label),
            ])

    # Summary
    summary = {
        "dataset": dataset_name,
        "model": MODEL_NAME,
        "seed": SEED,
        "epochs": epochs,
        "training_log_history": trainer.state.log_history,
        "device": device,
        "n_classes": len(labels),
        "n_train": len(train_records),
        "n_test": len(test_records),
        "training_seconds": round(training_seconds, 2),
        "metrics": {
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
        },
        "per_class_report": report,
        "labels": labels,
        "split": (
            "Original KB description + paraphrases 1-4 for training; "
            "paraphrase 5 per class for testing."
        ),
        "limitation": (
            "Small curated held-out paraphrase set. "
            "Metrics do not establish generalization to unseen "
            "real-world descriptions or network traffic."
        ),
    }

    summary_path = result_dir / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save trained model and tokenizer
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    # Console report
    print("\n========== EVALUATION RESULTS ==========")
    print(f"Dataset:          {dataset_name}")
    print(f"Classes:          {len(labels)}")
    print(f"Training samples: {len(train_records)}")
    print(f"Testing samples:  {len(test_records)}")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro Precision:  {macro_precision:.4f}")
    print(f"Macro Recall:     {macro_recall:.4f}")
    print(f"Macro F1:         {macro_f1:.4f}")

    print("\nPer-class report:")
    print(classification_report(
        true_ids,
        predicted_ids,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
    ))

    print("\nSaved model:", model_dir)
    print("Saved evaluation:", result_dir)

    return summary

# --------------------------------------------------
# COMMAND-LINE ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train a DistilBERT KB-text surrogate classifier."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ciciot2023", "edgeiiotset"],
        help="Dataset-specific model to train.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3).",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    train_and_evaluate(
        dataset_name=args.dataset,
        epochs=args.epochs,
    )