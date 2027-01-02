import json
from pathlib import Path
import numpy as np
from src.retrieval.retrieve import _get_model

STATS = Path(__file__).resolve().parents[2] / "data" / "stats"
THRESHOLD = 0.0  # tuned on the handmade set

def check(text, label, dataset):
    path = STATS / f"centroids_{dataset}.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    vec = _get_model().encode([text], normalize_embeddings=True)[0]
    s = np.asarray(data["centroids"]) @ vec
    k = data["labels"].index(label)
    margin = float(s[k] - np.delete(s, k).max())
    return {"margin": round(margin, 4), "flagged": margin < THRESHOLD}