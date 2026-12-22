"""
Task 2: word-frequency table + class centroid embeddings.

Run from the repo root:
    python scripts/build_class_stats.py

Reads  : data/kb/kb_<dataset>.jsonl and data/kb/paraphrases_<dataset>_*.jsonl
         (the same files retrieve.py searches)
Writes : data/stats/word_freq_<dataset>.csv
         data/stats/centroids_<dataset>.json
         data/stats/centroid_check_<dataset>.json

Word-frequency table (used later by the domain-adapted FGWS layer):
    word, count, doc_freq, class_count
    count       = total occurrences in all KB + paraphrase descriptions
    doc_freq    = number of descriptions containing the word
    class_count = number of different classes whose descriptions use it

Class centroids (used later by the semantic consistency layer):
    one vector per class = average MiniLM embedding of that class's
    descriptions (original + paraphrases), re-normalised to length 1.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.retrieve import KB_DIR, MODEL_NAME  # noqa: E402

DATASETS = ["ciciot2023", "edgeiiotset"]
OUT_DIR = REPO_ROOT / "data" / "stats"
TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def load_docs(dataset):
    files = [KB_DIR / f"kb_{dataset}.jsonl"]
    files += sorted(KB_DIR.glob(f"paraphrases_{dataset}_*.jsonl"))
    docs = []
    for path in files:
        with open(path, encoding="utf-8-sig") as f:
            docs += [json.loads(line) for line in f if line.strip()]
    return docs, files


def build_word_freq(docs, dataset):
    count, doc_freq, classes = Counter(), Counter(), defaultdict(set)
    for d in docs:
        toks = TOKEN.findall(d["description"].lower())
        count.update(toks)
        doc_freq.update(set(toks))
        for t in set(toks):
            classes[t].add(d["label"])
    rows = sorted(count, key=lambda w: (-count[w], w))
    with open(OUT_DIR / f"word_freq_{dataset}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word", "count", "doc_freq", "class_count"])
        for word in rows:
            w.writerow([word, count[word], doc_freq[word], len(classes[word])])
    return len(rows), sum(count.values())


def build_centroids(docs, dataset, model):
    vecs = model.encode([d["description"] for d in docs],
                        normalize_embeddings=True).astype("float32")
    labels = sorted({d["label"] for d in docs})
    idx = {l: [i for i, d in enumerate(docs) if d["label"] == l] for l in labels}
    cents = []
    for l in labels:
        c = vecs[idx[l]].mean(axis=0)
        cents.append(c / np.linalg.norm(c))
    C = np.vstack(cents)

    with open(OUT_DIR / f"centroids_{dataset}.json", "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME, "dataset": dataset, "n_docs": len(docs),
                   "labels": labels,
                   "docs_per_class": {l: len(idx[l]) for l in labels},
                   "centroids": np.round(C, 6).tolist()}, f)

    # sanity check: does each description sit nearest to its own class centroid?
    sims = vecs @ C.T
    nearest = sims.argmax(axis=1)
    wrong = [{"id": d["id"], "label": d["label"], "nearest_centroid": labels[nearest[i]]}
             for i, d in enumerate(docs) if labels[nearest[i]] != d["label"]]
    cc = C @ C.T
    np.fill_diagonal(cc, -1)
    pairs = sorted(((cc[i, j], labels[i], labels[j])
                    for i in range(len(labels)) for j in range(i + 1, len(labels))),
                   reverse=True)[:8]
    check = {
        "n_docs": len(docs), "n_classes": len(labels),
        "docs_nearest_own_centroid": len(docs) - len(wrong),
        "nearest_own_centroid_pct": round(100.0 * (len(docs) - len(wrong)) / len(docs), 1),
        "misassigned_docs": wrong,
        "most_similar_centroid_pairs": [{"cos": round(float(s), 3), "a": a, "b": b}
                                        for s, a, b in pairs],
        "classes_with_one_doc": [l for l in labels if len(idx[l]) == 1],
        "note": "centroids are built from the same docs, so this check is optimistic",
    }
    with open(OUT_DIR / f"centroid_check_{dataset}.json", "w", encoding="utf-8") as f:
        json.dump(check, f, indent=2)
    return check


def main():
    from sentence_transformers import SentenceTransformer
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODEL_NAME)
    for dataset in DATASETS:
        docs, files = load_docs(dataset)
        n_words, n_tokens = build_word_freq(docs, dataset)
        check = build_centroids(docs, dataset, model)
        print(f"\n{dataset}")
        print(f"  files read      : {', '.join(p.name for p in files)}")
        print(f"  descriptions    : {len(docs)} in {check['n_classes']} classes")
        print(f"  word table      : {n_words} distinct words, {n_tokens} tokens")
        print(f"  nearest centroid: {check['docs_nearest_own_centroid']}/{len(docs)} "
              f"({check['nearest_own_centroid_pct']}%)")
        if check["classes_with_one_doc"]:
            print(f"  classes with only 1 description: {len(check['classes_with_one_doc'])}")
        print("  most similar class pairs:")
        for p in check["most_similar_centroid_pairs"][:5]:
            print(f"    {p['cos']:.3f}  {p['a']}  <->  {p['b']}")
        for m in check["misassigned_docs"][:5]:
            print(f"  MISASSIGNED: {m['id']} -> {m['nearest_centroid']}")
    print(f"\nSaved files in {OUT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
