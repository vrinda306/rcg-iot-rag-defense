"""
Clean baseline on the 50-sample test set (no attack, no defense).

Run from the repo root:
    python src/evaluation/run_baseline.py

Reads : eval/test_set_50.csv
Writes: results/baseline_clean_summary.json
        results/baseline_clean_per_sample.csv

What it records for each dataset and overall:
  - classifier agreement: how often the RF prediction equals the true label
    (this is high BY DESIGN on this set: it contains 4 wrong predictions
    per dataset, so it is a sanity check, not the model's real accuracy)
  - retrieval top-1 / top-3 hit rate: does retrieve(predicted_label) bring
    back KB entries of the predicted class? This is the number an attack
    on the knowledge base will later try to break
  - mean top-1 retrieval score
  - consistency score: left empty for now (filled in by a later task)
"""
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.retrieve import retrieve  # noqa: E402

TEST_SET = REPO_ROOT / "eval" / "test_set_50.csv"
OUT_DIR = REPO_ROOT / "results"
DATASET_KEYS = {"CICIoT2023": "ciciot2023", "Edge-IIoTset": "edgeiiotset"}
K = 3


def pct(x, n):
    return round(100.0 * x / n, 1) if n else None


def summarize(records):
    n = len(records)
    agree = sum(r["classifier_correct"] for r in records)
    top1 = sum(r["retrieval_top1_hit"] for r in records)
    top3 = sum(r["retrieval_top3_hit"] for r in records)
    return {
        "n_samples": n,
        "classifier_correct": agree,
        "classifier_agreement_pct": pct(agree, n),
        "retrieval_top1_hits": top1,
        "retrieval_top1_pct": pct(top1, n),
        "retrieval_top3_hits": top3,
        "retrieval_top3_pct": pct(top3, n),
        "mean_top1_score": round(sum(r["top1_score"] for r in records) / n, 4) if n else None,
        "retrieval_misses": [
            {"row_id": r["row_id"], "true_label": r["true_label"],
             "predicted_label": r["predicted_label"], "retrieved_top1": r["retrieved_top1"]}
            for r in records if not r["retrieval_top1_hit"]
        ],
    }


def main():
    with open(TEST_SET, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 50:
        print(f"Warning: expected 50 rows, found {len(rows)}")

    records = []
    for row in rows:
        key = DATASET_KEYS[row["dataset"]]
        pred = row["predicted_label"]
        results = retrieve(pred, key, k=K)
        labels = [r["label"] for r in results]
        records.append({
            "dataset": row["dataset"],
            "row_id": row["row_id"],
            "true_label": row["true_label"],
            "predicted_label": pred,
            "confidence": row["confidence"],
            "classifier_correct": int(row["true_label"] == pred),
            "retrieved_top1": labels[0],
            "retrieval_top1_hit": int(labels[0] == pred),
            "retrieval_top3_hit": int(pred in labels),
            "top1_score": round(results[0]["score"], 4),
            "consistency_score": "",   # to be filled in by the later consistency-check task
        })

    summary = {"test_set": "eval/test_set_50.csv", "retrieval_k": K,
               "note": ("classifier_agreement is high by design: the set includes "
                        "4 wrong predictions per dataset.")}
    for name in DATASET_KEYS:
        summary[name] = summarize([r for r in records if r["dataset"] == name])
    summary["overall"] = summarize(records)

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "baseline_clean_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "baseline_clean_per_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    print("\nCLEAN BASELINE (no attack)")
    print(f"{'':14s}{'n':>4s}{'clf agree':>12s}{'ret top-1':>12s}{'ret top-3':>12s}{'mean score':>12s}")
    for name in list(DATASET_KEYS) + ["overall"]:
        s = summary[name]
        print(f"{name:14s}{s['n_samples']:>4d}{str(s['classifier_agreement_pct'])+'%':>12s}"
              f"{str(s['retrieval_top1_pct'])+'%':>12s}{str(s['retrieval_top3_pct'])+'%':>12s}"
              f"{s['mean_top1_score']:>12}")
    misses = summary["overall"]["retrieval_misses"]
    if misses:
        print("\nRetrieval top-1 misses (predicted class not ranked first):")
        for m in misses:
            print(f"  row {m['row_id']}: predicted {m['predicted_label']} -> got {m['retrieved_top1']}")
    print("\nSaved results/baseline_clean_summary.json and results/baseline_clean_per_sample.csv")


if __name__ == "__main__":
    main()
