import csv, json, random, re
from pathlib import Path
import torch
from nltk.corpus import wordnet as wn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

root = Path(__file__).resolve().parents[1]
STOP = set("a an the of to in on for and or by with from is are be as at that this it its can may into".split())
TECH = set("tcp syn udp icmp ip http https dns arp mqtt modbus ack rst fin psh sql xss os iot ddos dos mitm "
           "flood scan spoof inject internet get post cpu ssh ftp telnet".split())

def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]

data, pairs = {}, []
for ds in ["ciciot2023", "edgeiiotset"]:
    protected = set(TECH)
    for r in read(root / f"data/kb/kb_{ds}.jsonl"):
        for part in re.split(r"[_\-\s]+", r["label"]):
            protected.add(part.lower())
            protected.update(w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", part) if len(w) > 2)
    protected |= {w + e for w in protected for e in ["s", "es", "ed", "ing"]}
    with open(root / f"data/stats/word_freq_{ds}.csv", encoding="utf-8") as f:
        freq = {r["word"]: int(r["count"]) for r in csv.DictReader(f)}
    path = str(root / "models/surrogate" / ds)
    data[ds] = (protected, freq, AutoTokenizer.from_pretrained(path),
                AutoModelForSequenceClassification.from_pretrained(path).eval())
    pairs += [(ds, a) for a in read(root / f"results/attack/textfooler_{ds}.jsonl") if a["success"]]

def score(ds, text, label, delta):
    protected, freq, tok, model = data[ds]
    def swap(m):
        word = m.group()
        w = word.lower()
        parts = [w, *re.split(r"[-']", w)]
        if w in STOP or any(p in protected for p in parts) or freq.get(w, 0) > delta:
            return word
        syns = {l.name().lower() for s in wn.synsets(w) for l in s.lemmas() if "_" not in l.name()}
        best = max(sorted(syns), key=lambda s: freq.get(s, 0), default=w)
        return best if freq.get(best, 0) > freq.get(w, 0) else word
    new = re.sub(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", swap, text)
    enc = tok([text, new], padding=True, truncation=True, max_length=192,
              return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        p = model(**enc).logits.softmax(-1)[:, model.config.label2id[label]]
    return float(p[0] - p[1])

random.seed(42)
random.shuffle(pairs)
test, tune = pairs[:10], pairs[10:]

def run(items, delta):
    return [(ds, a["id"], kind, score(ds, a[key], a["label"], delta))
            for ds, a in items for kind, key in [("clean", "original"), ("adv", "adversarial")]]

best = None
for delta in [0, 1, 2, 3, 5]:
    rows = run(tune, delta)
    vals = sorted({r[3] for r in rows if r[3] >= 0} | {0.0})
    for g in [0.0] + [(a + b) / 2 for a, b in zip(vals, vals[1:])]:
        tp = sum(r[3] > g for r in rows if r[2] == "adv") / len(tune)
        tn = sum(r[3] <= g for r in rows if r[2] == "clean") / len(tune)
        if best is None or (tp + tn) / 2 > best[0]:
            best = ((tp + tn) / 2, delta, g)

_, delta, gamma = best
rows = run(test, delta)
out = root / "results/fgws_smoke"
out.mkdir(parents=True, exist_ok=True)
with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "id", "kind", "score", "flagged"])
    w.writerows([*r, r[3] > gamma] for r in rows)
(out / "threshold.json").write_text(json.dumps({"delta": delta, "gamma": gamma, "seed": 42}))
print("delta", delta, "gamma", round(gamma, 4))
for kind in ["clean", "adv"]:
    print(kind, "flagged", sum(r[3] > gamma for r in rows if r[2] == kind), "of", len(test))