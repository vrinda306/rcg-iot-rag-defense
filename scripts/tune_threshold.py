import csv, json
from pathlib import Path

folder = Path("results/handmade_consistency_evaluation")
with open(folder / "handmade_consistency_scores.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

right = [float(r["consistency_margin"]) for r in rows if r["case_type"] == "correct"]
wrong = [float(r["consistency_margin"]) for r in rows if r["case_type"] == "wrong"]

def score(t):
    caught = sum(m < t for m in wrong) / len(wrong)
    passed = sum(m >= t for m in right) / len(right)
    return (caught + passed) / 2

values = sorted(right + wrong)
options = [0.0] + [(a + b) / 2 for a, b in zip(values, values[1:])]
best = max(options, key=lambda t: (score(t), -abs(t)))

result = {
    "threshold": best,
    "balanced_accuracy": score(best),
    "wrong_flagged": sum(m < best for m in wrong),
    "correct_flagged": sum(m < best for m in right),
}
(folder / "threshold.json").write_text(json.dumps(result, indent=2))
print(result)