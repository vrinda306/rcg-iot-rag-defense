import json, sys
from pathlib import Path
import faiss

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.retrieval.retrieve import _get_model, _load

def embed(texts):
    return _get_model().encode(texts, normalize_embeddings=True).astype("float32")

out_dir = root / "results" / "attack"
for ds in ["ciciot2023", "edgeiiotset"]:
    _, clean_docs = _load(ds)
    with open(root / "data" / "kb" / f"kb_{ds}_poisoned.jsonl", encoding="utf-8") as f:
        poisons = [json.loads(l) for l in f if l.strip()]

    docs = clean_docs + poisons
    vectors = embed([d["description"] for d in docs])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    rows = []
    for p in poisons:
        label = p["label"]
        query = label.replace("_", " ").replace("-", " ")
        scores, ids = index.search(embed([query]), 3)
        top = [{"id": docs[i]["id"], "label": docs[i]["label"],
                "score": float(s), "poisoned": docs[i].get("poisoned", False)}
               for i, s in zip(ids[0], scores[0])]
        hits = [n for n, t in enumerate(top, 1) if t["id"] == p["id"]]
        rows.append({"label": label, "rank": hits[0] if hits else None, "top3": top})

    n = len(rows)
    top3 = sum(r["rank"] is not None for r in rows)
    top1 = sum(r["rank"] == 1 for r in rows)
    print(f"{ds}: poisoned doc in top 3: {top3}/{n} ({100*top3/n:.1f}%), "
          f"ranked first: {top1}/{n}")

    with open(out_dir / f"retrieval_asr_{ds}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)