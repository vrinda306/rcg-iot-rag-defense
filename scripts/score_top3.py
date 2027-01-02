import csv, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with open(root / "results/consistency_poisoned/scores.csv", encoding="utf-8") as f:
    scores = {(r["dataset"], r["id"]): r for r in csv.DictReader(f)}

total = flagged = 0
for ds in ["ciciot2023", "edgeiiotset"]:
    path = root / f"results/attack/retrieval_asr_{ds}.json"
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row["rank"] is None:
            continue
        s = scores[(ds, row["top3"][row["rank"] - 1]["id"])]
        total += 1
        flagged += s["flagged"] == "True"
        print(ds, s["id"], "rank", row["rank"], "margin", s["margin"], "flagged", s["flagged"])

print("Top-3 poisoned flagged:", flagged, "of", total)

bad = [(d, i) for (d, i), r in scores.items() if r["kind"] == "poisoned" and r["flagged"] == "True"]
already = sum(scores[(d, i.removesuffix("_adv"))]["flagged"] == "True" for d, i in bad)
print("Flagged poisoned whose original was also flagged:", already, "of", len(bad))