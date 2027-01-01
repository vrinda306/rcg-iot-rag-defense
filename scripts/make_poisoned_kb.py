import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]

for ds in ["ciciot2023", "edgeiiotset"]:
    with open(root / "data" / "kb" / f"kb_{ds}.jsonl", encoding="utf-8-sig") as f:
        clean = {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}
    with open(root / "results" / "attack" / f"textfooler_{ds}.jsonl", encoding="utf-8") as f:
        attacks = [json.loads(l) for l in f if l.strip()]

    out_path = root / "data" / "kb" / f"kb_{ds}_poisoned.jsonl"
    count = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for a in attacks:
            if not a["success"]:
                continue
            entry = dict(clean[a["id"]])
            entry["id"] = f"{a['id']}_adv"
            entry["description"] = a["adversarial"]
            entry["poisoned"] = True   # for evaluation only
            out.write(json.dumps(entry) + "\n")
            count += 1
    print(ds, count, "poisoned entries ->", out_path.name)