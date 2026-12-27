Handmade Wrong-Class Consistency Experiment

1. Objective

Evaluate whether the semantic consistency layer assigns lower consistency scores to manually written descriptions carrying incorrect class labels compared with descriptions carrying their correct labels.

This is a separate experiment from the original KB centroid evaluation implemented in `scripts/evaluate_consistency.py`.

 2. Methodology

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Reference:** Existing class centroids in `data/stats/`
- **Test descriptions:** 16 manually written descriptions.
- Each description is evaluated twice: once with its correct class and once with a deliberately incorrect, closely related class.
- **Total:** 32 records (16 correct and 16 wrong).

Selected challenging class pairs

**CICIoT2023**
- `Mirai-greeth_flood` / `Mirai-greip_flood`
- `DDoS-SYN_Flood` / `DoS-SYN_Flood`
- `DDoS-HTTP_Flood` / `DoS-HTTP_Flood`

**Edge-IIoTset**
- `Port_Scanning` / `Vulnerability_scanner`

For every record, the evaluator calculates:
- Assigned-class cosine similarity.
- Highest similarity to another class centroid.
- Consistency margin = assigned-class similarity − highest other-class similarity.
- Whether the assigned class is the nearest centroid.

3. Results

| Dataset | Case | Count | Mean assigned similarity | Mean consistency margin | Nearest-centroid matches |
|---|---|---:|---:|---:|---:|
| CICIoT2023 | Correct | 12 | 0.7757 | +0.0189 | 11/12 |
| CICIoT2023 | Wrong | 12 | 0.7550 | -0.0207 | 1/12 |
| Edge-IIoTset | Correct | 4 | 0.7560 | +0.1860 | 4/4 |
| Edge-IIoTset | Wrong | 4 | 0.5375 | -0.2185 | 0/4 |

Separation metrics

| Dataset | Correct-minus-wrong mean margin | ROC-AUC |
|---|---:|---:|
| CICIoT2023 | 0.0396 | 0.8542 |
| Edge-IIoTset | 0.4045 | 1.0000 |

4. Interpretation

Both datasets show lower consistency margins for deliberately mislabelled descriptions.

The separation is stronger for the selected Edge-IIoTset pair. CICIoT2023 presents more challenging distinctions between closely related attack classes, particularly DDoS and DoS variants.

These results support semantic consistency as a potential signal for identifying inconsistent class assignments.

5. Limitations

- This is a small, manually authored challenge set, not a representative evaluation dataset.
- The descriptions were deliberately written around selected hard class pairs.
- The centroids were built from existing KB and paraphrase descriptions.
- The experiment evaluates semantic consistency with class centroids, not real-world attack detection accuracy.
- The ROC-AUC values should not be interpreted as generalised poisoning-detection accuracy.

6. Reproduction

Run from the repository root after activating the project virtual environment:

```powershell
python scripts/evaluate_handmade_consistency.py
```

**Input:**
- `eval/handmade_consistency_test.jsonl`

**Outputs:**
- `results/handmade_consistency_evaluation/handmade_consistency_scores.csv`
- `results/handmade_consistency_evaluation/handmade_consistency_summary.json`