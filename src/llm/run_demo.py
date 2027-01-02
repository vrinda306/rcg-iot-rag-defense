import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.kb_lookup import get_description
from src.retrieval.retrieve import retrieve
from src.defense.consistency import check
from src.llm.report_generator import (
    build_report_prompt,
    generate_report,
)

DATASETS = {
    "ciciot2023": {
        "predictions": REPO_ROOT / "results" / "rf_ciciot_multiclass_v1_test_predictions.csv",
        "benign_label": "BenignTraffic",
        "out_dir": REPO_ROOT / "results" / "pipeline_demo",
    },
    "edgeiiotset": {
        "predictions": REPO_ROOT / "results" / "rf_multiclass_v1_test_predictions.csv",
        "benign_label": "Normal",
        "out_dir": REPO_ROOT / "results" / "pipeline_demo_edgeiiotset",
    },
}

def pick_examples(predictions, benign_label):
    correct_attack = benign = wrong = None

    with open(predictions, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            true = row["true_label"]
            pred = row["predicted_label"]

            if correct_attack is None and true == pred and true != benign_label:
                correct_attack = row
            elif benign is None and true == pred == benign_label:
                benign = row
            elif wrong is None and true != pred:
                wrong = row

            if correct_attack and benign and wrong:
                break

    return [
        ("1_correct_attack", correct_attack),
        ("2_benign", benign),
        ("3_wrong_prediction", wrong),
    ]


def main(dataset):
    if dataset not in DATASETS:
        sys.exit(
            f"Unknown dataset '{dataset}'. "
            f"Use: {', '.join(DATASETS)}"
        )

    cfg = DATASETS[dataset]
    predictions = cfg["predictions"]
    out_dir = cfg["out_dir"]

    if not predictions.exists():
        sys.exit(f"Prediction file not found: {predictions}")

    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for name, row in pick_examples(
        predictions, cfg["benign_label"]
    ):
        if row is None:
            print(f"Skipping {name}: no matching example found.")
            continue

        true_label = row["true_label"]
        predicted_label = row["predicted_label"]
        confidence = float(row["confidence"])

        # Retrieve the predicted class description from the KB.
        retrieved = retrieve(predicted_label, dataset, k=3)
        for d in retrieved:
            d.update(check(d["description"], d["label"], dataset))
            print(d["label"], d["margin"], "FLAGGED" if d["flagged"] else "ok")
        kb_docs = "\n\n".join(
        f"[{i}] ({d['label']}) {d['description']}" for i, d in enumerate(retrieved, 1)        )
        baseline_description = get_description(predicted_label, dataset)
        # Construct the prompt.
        prompt = build_report_prompt(
            predicted_label,
            confidence,
            kb_docs,
        )

        # Generate the report through the LLM interface.
        report = generate_report(
            true_label,
            predicted_label,
            confidence,
            kb_docs,
        )

        # Save prompt and generated output separately.
        (out_dir / f"example_{name}_prompt.txt").write_text(
            prompt, encoding="utf-8"
        )

        (out_dir / f"example_{name}_generated_report.txt").write_text(
            report, encoding="utf-8"
        )

        results.append({
            "example": name,
            "row_id": row.get("row_in_sample", row.get("row_in_deduped_sample")),
            "true_label": true_label,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "description": kb_docs,
            "prompt": prompt,
            "report": report,
            "retrieved": [
            {"id": d.get("id"), "label": d["label"], "score": round(d["score"], 3), "margin": d["margin"], "flagged": d["flagged"]}                for d in retrieved
            ],
            "baseline_description": baseline_description,
        })

        print("=" * 60)
        print(f"EXAMPLE: {name} ({dataset})")
        print(f"True label: {true_label}")
        print(f"Predicted label: {predicted_label}")
        print(f"Confidence: {confidence:.1%}")
        print("\nREPORT:")
        print(report)

    output_file = out_dir / "pipeline_demo_examples.json"

    output_file.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else "ciciot2023"
    main(dataset)
