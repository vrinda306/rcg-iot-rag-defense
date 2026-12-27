import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.retrieve import MODEL_NAME

INPUT = ROOT / "eval" / "handmade_consistency_test.jsonl"
STATS_DIR = ROOT / "data" / "stats"
OUT_DIR = ROOT / "results" / "handmade_consistency_evaluation"


def load_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def main():
    records = load_jsonl(INPUT)
    model = SentenceTransformer(MODEL_NAME)

    results = []
    grouped = defaultdict(list)

    for dataset in sorted({r["dataset"] for r in records}):
        centroid_path = STATS_DIR / f"centroids_{dataset}.json"
        with open(centroid_path, encoding="utf-8-sig") as f:
            centroid_data = json.load(f)

        if centroid_data["model"] != MODEL_NAME:
            raise ValueError(f"Embedding model mismatch for {dataset}")

        labels = centroid_data["labels"]
        centroids = normalize_rows(
            np.asarray(centroid_data["centroids"], dtype=np.float32)
        )

        dataset_records = [r for r in records if r["dataset"] == dataset]

        for r in dataset_records:
            if r["actual_class"] not in labels:
                raise ValueError(f"Unknown actual class: {r['actual_class']}")
            if r["assigned_class"] not in labels:
                raise ValueError(f"Unknown assigned class: {r['assigned_class']}")

        embeddings = model.encode(
            [r["description"] for r in dataset_records],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype(np.float32)

        similarities = embeddings @ centroids.T

        for i, r in enumerate(dataset_records):
            assigned_idx = labels.index(r["assigned_class"])
            assigned_similarity = float(similarities[i, assigned_idx])

            other_scores = similarities[i].copy()
            other_scores[assigned_idx] = -np.inf
            best_other_idx = int(np.argmax(other_scores))
            best_other_similarity = float(other_scores[best_other_idx])

            nearest_idx = int(np.argmax(similarities[i]))
            margin = assigned_similarity - best_other_similarity

            row = {
                "id": r["id"],
                "dataset": dataset,
                "pair": r["pair"],
                "case_type": r["case_type"],
                "actual_class": r["actual_class"],
                "assigned_class": r["assigned_class"],
                "nearest_centroid_class": labels[nearest_idx],
                "assigned_similarity": assigned_similarity,
                "best_other_class": labels[best_other_idx],
                "best_other_similarity": best_other_similarity,
                "consistency_margin": margin,
                "assigned_is_nearest": labels[nearest_idx] == r["assigned_class"],
            }
            results.append(row)
            grouped[(dataset, r["case_type"])].append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_DIR / "handmade_consistency_scores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "experiment": "Handmade correct-label vs wrong-label consistency test",
        "embedding_model": MODEL_NAME,
        "total_records": len(results),
        "description": (
            "Sixteen manually written descriptions are each evaluated with "
            "their correct class and a deliberately incorrect, closely related "
            "class. Existing KB class centroids are used."
        ),
        "datasets": {},
        "limitations": [
            "This is a small manually authored challenge set, not a representative test set.",
            "The centroids were built from the existing KB and paraphrase documents.",
            "Results measure semantic consistency with these centroids, not real-world attack detection accuracy."
        ]
    }

    for dataset in sorted({r["dataset"] for r in records}):
        dataset_summary = {}

        for case_type in ("correct", "wrong"):
            rows = grouped[(dataset, case_type)]
            margins = [r["consistency_margin"] for r in rows]
            assigned_sims = [r["assigned_similarity"] for r in rows]

            dataset_summary[case_type] = {
                "count": len(rows),
                "mean_assigned_similarity": float(np.mean(assigned_sims)),
                "mean_consistency_margin": float(np.mean(margins)),
                "nearest_centroid_matches_assigned": sum(
                    r["assigned_is_nearest"] for r in rows
                ),
                "nearest_centroid_accuracy_pct": (
                    100.0 * sum(r["assigned_is_nearest"] for r in rows) / len(rows)
                )
            }

        correct_margins = [
            r["consistency_margin"] for r in grouped[(dataset, "correct")]
        ]
        wrong_margins = [
            r["consistency_margin"] for r in grouped[(dataset, "wrong")]
        ]

        y_true = [1] * len(correct_margins) + [0] * len(wrong_margins)
        scores = correct_margins + wrong_margins

        dataset_summary["comparison"] = {
            "mean_margin_difference_correct_minus_wrong": (
                float(np.mean(correct_margins) - np.mean(wrong_margins))
            ),
            "roc_auc_using_consistency_margin": float(roc_auc_score(y_true, scores)),
        }

        summary["datasets"][dataset] = dataset_summary

    summary_path = OUT_DIR / "handmade_consistency_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nHandmade consistency evaluation")
    print("=" * 42)

    for dataset, data in summary["datasets"].items():
        print(f"\n{dataset}")
        for case_type in ("correct", "wrong"):
            item = data[case_type]
            print(
                f"  {case_type:7s}: n={item['count']}, "
                f"mean assigned similarity={item['mean_assigned_similarity']:.4f}, "
                f"mean margin={item['mean_consistency_margin']:.4f}, "
                f"nearest-centroid matches={item['nearest_centroid_matches_assigned']}/{item['count']}"
            )

        comparison = data["comparison"]
        print(
            "  Correct - wrong mean margin: "
            f"{comparison['mean_margin_difference_correct_minus_wrong']:.4f}"
        )
        print(
            "  ROC-AUC (consistency margin): "
            f"{comparison['roc_auc_using_consistency_margin']:.4f}"
        )

    print(f"\nSaved per-document scores: {csv_path.relative_to(ROOT)}")
    print(f"Saved summary: {summary_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
