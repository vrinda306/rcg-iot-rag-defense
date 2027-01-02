import json
from pathlib import Path
from transformers import AutoTokenizer, pipeline

root = Path(__file__).resolve().parents[1]

for ds in ["ciciot2023", "edgeiiotset"]:
    path = str(root / "models" / "surrogate" / ds)
    tok = AutoTokenizer.from_pretrained(path)
    tok.model_input_names = ["input_ids", "attention_mask"]
    clf = pipeline("text-classification", model=path, tokenizer=tok)
    with open(root / "data" / "kb" / f"kb_{ds}.jsonl", encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    wrong = []
    for r in rows:
        pred = clf(r["description"], truncation=True, max_length=192)[0]["label"]
        if pred != r["label"]:
            wrong.append((r["label"], pred))

    print(f"\n{ds}: {len(rows) - len(wrong)}/{len(rows)} correct")
    for true, pred in wrong:
        print(f"  {true} -> {pred}")