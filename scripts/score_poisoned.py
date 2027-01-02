import csv, json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from build_class_stats import REPO_ROOT as ROOT, MODEL_NAME, load_docs

T = json.loads((ROOT / "results/handmade_consistency_evaluation/threshold.json").read_text())["threshold"]
OUT = ROOT / "results/consistency_poisoned"
OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]

def unit(v):
    return v / np.linalg.norm(v)

model = SentenceTransformer(MODEL_NAME)
rows = []
for ds in ["ciciot2023", "edgeiiotset"]:
    docs, files = load_docs(ds)
    originals = read(files[0])
    adv = {r["id"]: r for r in read(ROOT / f"data/kb/kb_{ds}_poisoned.jsonl")}
    vecs = model.encode([d["description"] for d in docs], normalize_embeddings=True)
    labels = sorted({d["label"] for d in docs})
    full = np.vstack([unit(vecs[[d["label"] == l for d in docs]].mean(axis=0)) for l in labels])

    for i, d in enumerate(originals):  # originals are the first docs loaded
        k = labels.index(d["label"])
        rest = [j for j, x in enumerate(docs) if x["label"] == d["label"] and j != i]
        if not rest:
            print("skipped, no other document in class:", d["id"])
            continue
        C = full.copy()
        C[k] = unit(vecs[rest].mean(axis=0))

        versions = [("clean", d)]
        if f"{d['id']}_adv" in adv:
            versions.append(("poisoned", adv[f"{d['id']}_adv"]))
        for kind, doc in versions:
            s = C @ model.encode(doc["description"], normalize_embeddings=True)
            margin = float(s[k] - np.delete(s, k).max())
            rows.append({"dataset": ds, "id": doc["id"], "kind": kind,
                         "margin": round(margin, 6), "flagged": margin < T})

with open(OUT / "scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

for ds in ["ciciot2023", "edgeiiotset"]:
    for kind in ["clean", "poisoned"]:
        sel = [r for r in rows if r["dataset"] == ds and r["kind"] == kind]
        print(ds, kind, "flagged", sum(r["flagged"] for r in sel), "of", len(sel))
