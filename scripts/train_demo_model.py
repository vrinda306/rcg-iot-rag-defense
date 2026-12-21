from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data" / "processed" / "sample_ciciot_v1.parquet"
OUT_DIR = REPO_ROOT / "models" / "demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUT_DIR / "rf_demo_ciciot.joblib"

df = pd.read_parquet(DATA)

# Up to 600 random rows per class, so every class appears (about 20k rows)
shuffled = df.sample(frac=1, random_state=42)
train = shuffled.groupby("label").head(600)
rest = shuffled.drop(train.index)
check = rest.sample(min(5000, len(rest)), random_state=42)

X_train, y_train = train.drop(columns=["label"]), train["label"]
X_check, y_check = check.drop(columns=["label"]), check["label"]

rf = RandomForestClassifier(
    n_estimators=20, max_depth=12, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

joblib.dump(rf, MODEL_PATH, compress=3)

size_mb = MODEL_PATH.stat().st_size / 1_000_000
print("training rows:", len(train), "| classes:", y_train.nunique())
print("accuracy on 5000 unseen rows:", round(rf.score(X_check, y_check), 3))
print("model size (MB):", round(size_mb, 2))
if size_mb > 25:
    print("WARNING: over 25 MB, lower n_estimators or max_depth")

(OUT_DIR / "README.md").write_text(
    "# Demo model\n\n"
    "rf_demo_ciciot.joblib is a small Random Forest (20 trees, max_depth 12) "
    "trained on about 20k rows of data/processed/sample_ciciot_v1.parquet.\n"
    "It is for demos and tests only. It is NOT the evaluated model.\n",
    encoding="utf-8",
)