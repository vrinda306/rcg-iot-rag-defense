"""
Build the 50-sample evaluation set (25 CICIoT2023 + 25 Edge-IIoTset)
from the RF test-prediction CSVs in results/.

Usage (from the repo root):
    python make_test_set.py \
        --cic  results/<cic_rf_test_predictions>.csv \
        --edge results/<edge_rf_test_predictions>.csv

Output: eval/test_set_50.csv with columns
    dataset, row_id, true_label, predicted_label, confidence

If the script cannot find a column, it prints the CSV's column names.
Then pass the right one with --true-col / --pred-col / --conf-col / --id-col.
"""
import argparse, random, re, sys
import pandas as pd

SEED = 42
N_PER_DATASET = 25
N_WRONG = 4          # wrong predictions to include per dataset
N_BENIGN = 2         # benign/normal samples (correctly predicted) per dataset

# Column-name guesses (lowercase). Override with the CLI flags if needed.
ID_CANDS   = ["row_id", "rowid", "id", "index", "idx", "sample_id"]
TRUE_CANDS = ["true_label", "y_true", "true", "label", "actual", "ground_truth", "target"]
PRED_CANDS = ["predicted_label", "pred_label", "y_pred", "prediction", "predicted", "pred"]
CONF_CANDS = ["confidence", "conf", "max_proba", "max_prob", "proba", "prob", "probability", "score"]

# Attack families, matched on the label text (case-insensitive).
FAMILIES = [
    ("benign",   r"benign|normal"),
    ("mirai",    r"mirai"),
    ("ddos",     r"ddos"),
    ("dos",      r"(?<!d)dos"),
    ("scan",     r"scan|recon|fingerprint|sweep|discovery"),
    ("web",      r"xss|sql|inject|upload|browser|hijack|http_flood"),
    ("mitm",     r"mitm|spoof|arp"),
    ("malware",  r"malware|backdoor|ransom"),
    ("password", r"password|brute|dictionary"),
]

# Lookalike pairs: (regex A, regex B). A sample qualifies if its true label
# is A or B, or if the model confused it with the other side.
LOOKALIKES = [
    (r"ddos|(?<!d)dos", r"mirai"),                         # DDoS/DoS vs Mirai floods
    (r"port.?scan",     r"vuln\w*.?scan"),                 # Port_Scanning vs Vulnerability_scanner
]


def family(label):
    s = str(label).lower()
    for name, pat in FAMILIES:
        if re.search(pat, s):
            return name
    return "other"


def pick_col(df, override, cands, what):
    if override:
        if override not in df.columns:
            sys.exit(f"Column '{override}' not found. Columns: {list(df.columns)}")
        return override
    lower = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in lower:
            return lower[c]
    sys.exit(f"Could not find the {what} column. Columns are: {list(df.columns)}\n"
             f"Pass it explicitly with the matching --*-col flag.")


def load(path, dataset, a):
    df = pd.read_csv(path)
    tcol = pick_col(df, a.true_col, TRUE_CANDS, "true label")
    pcol = pick_col(df, a.pred_col, PRED_CANDS, "predicted label")
    out = pd.DataFrame()
    # row id
    icol = a.id_col or next((df.columns[[c.lower() for c in df.columns].index(c)]
                             for c in ID_CANDS if c in [x.lower() for x in df.columns]), None)
    out["row_id"] = df[icol] if icol else df.index
    out["true_label"] = df[tcol].astype(str)
    out["predicted_label"] = df[pcol].astype(str)
    # confidence: a single column, or the max over per-class probability columns
    ccol = a.conf_col
    if ccol is None:
        lower = {c.lower(): c for c in df.columns}
        ccol = next((lower[c] for c in CONF_CANDS if c in lower), None)
    if ccol:
        out["confidence"] = df[ccol].astype(float)
    else:
        prob_cols = [c for c in df.columns if re.match(r"(proba?|prob)_", c.lower())]
        if not prob_cols:
            sys.exit(f"Could not find a confidence column. Columns are: {list(df.columns)}\n"
                     f"Pass it with --conf-col.")
        out["confidence"] = df[prob_cols].max(axis=1)
    out.insert(0, "dataset", dataset)
    return out.sort_values("row_id").reset_index(drop=True)   # fixed order -> reproducible


def is_lookalike(true, pred):
    t, p = str(true).lower(), str(pred).lower()
    for a, b in LOOKALIKES:
        in_a_t, in_b_t = re.search(a, t), re.search(b, t)
        in_a_p, in_b_p = re.search(a, p), re.search(b, p)
        if (in_a_t or in_b_t) and (in_a_p or in_b_p):
            return True
    return False


def in_lookalike_class(label):
    s = str(label).lower()
    return any(re.search(a, s) or re.search(b, s) for a, b in LOOKALIKES)


def select(df, n, rng):
    chosen, used = [], set()

    def take(pool, k, why):
        pool = [i for i in pool if i not in used]
        rng.shuffle(pool)
        for i in pool[:k]:
            used.add(i); chosen.append((i, why))

    correct = df[df.true_label == df.predicted_label]
    wrong   = df[df.true_label != df.predicted_label]

    # 1. benign / normal (correct)
    take([i for i in correct.index if family(df.at[i, "true_label"]) == "benign"],
         N_BENIGN, "benign")

    # 2. wrong predictions: lookalike confusions first, then spread over true classes
    wl = [i for i in wrong.index if is_lookalike(df.at[i, "true_label"], df.at[i, "predicted_label"])]
    take(wl, N_WRONG // 2, "wrong (lookalike confusion)")
    rest = [i for i in wrong.index if i not in used]
    rng.shuffle(rest)
    seen = {df.at[i, "true_label"] for i, _ in chosen}
    spread = [i for i in rest if df.at[i, "true_label"] not in seen]
    take(spread + rest, N_WRONG - sum(1 for _, w in chosen if w.startswith("wrong")), "wrong")

    # 3. lookalike groups: up to 2 different classes (1 correct sample each) per group
    groups = [r"ddos|(?<!d)dos", r"mirai", r"port.?scan", r"vuln\w*.?scan"]
    for g in groups:
        cls = sorted(c for c in df.true_label.unique() if re.search(g, str(c).lower()))
        rng.shuffle(cls)
        have = {df.at[i, "true_label"] for i, _ in chosen}
        cls = [c for c in cls if c not in have][:2]
        for c in cls:
            take([i for i in correct.index if df.at[i, "true_label"] == c], 1, "lookalike class")

    # 4. every attack family at least once
    for fam, _ in FAMILIES + [("other", "")]:
        if fam == "benign":
            continue
        if any(family(df.at[i, "true_label"]) == fam for i, _ in chosen):
            continue
        take([i for i in correct.index if family(df.at[i, "true_label"]) == fam], 1, f"family:{fam}")

    # 5. fill with classes not yet covered, round-robin
    while len(chosen) < n:
        covered = {df.at[i, "true_label"] for i, _ in chosen}
        todo = [c for c in sorted(df.true_label.unique()) if c not in covered]
        if not todo:                       # all classes covered: allow repeats
            todo = sorted(df.true_label.unique())
        rng.shuffle(todo)                  # random (seeded) order, not alphabetical
        before = len(chosen)
        for c in todo:
            if len(chosen) >= n:
                break
            take([i for i in correct.index if df.at[i, "true_label"] == c], 1, "class coverage")
        if len(chosen) == before:
            take(list(df.index), n - len(chosen), "fill")
            break
    return chosen[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cic", required=True)
    ap.add_argument("--edge", required=True)
    ap.add_argument("--out", default="eval/test_set_50.csv")
    ap.add_argument("--true-col"); ap.add_argument("--pred-col")
    ap.add_argument("--conf-col"); ap.add_argument("--id-col")
    a = ap.parse_args()

    rng = random.Random(SEED)
    parts = []
    for path, name in [(a.cic, "CICIoT2023"), (a.edge, "Edge-IIoTset")]:
        df = load(path, name, a)
        picked = select(df, N_PER_DATASET, rng)
        sub = df.loc[[i for i, _ in picked]].copy()
        print(f"\n{name}: {len(df)} rows, {df.true_label.nunique()} classes in file")
        print(f"  picked {len(sub)}, wrong predictions: {(sub.true_label != sub.predicted_label).sum()}")
        for (i, why) in picked:
            r = df.loc[i]
            print(f"  {why:28s} {r.true_label:28s} -> {r.predicted_label:28s} {r.confidence:.3f}")
        parts.append(sub)

    final = pd.concat(parts, ignore_index=True)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    final.to_csv(a.out, index=False)
    print(f"\nSaved {len(final)} rows to {a.out}")


if __name__ == "__main__":
    main()
