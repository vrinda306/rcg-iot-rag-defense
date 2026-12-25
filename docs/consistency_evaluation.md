# Knowledge Base Consistency Evaluation

## 1. Objective

This experiment evaluates the semantic consistency of the knowledge base (KB) descriptions used in the RCG IoT RAG Defense project.

The objective is to determine whether original attack descriptions are semantically closer to their own class centroid than to the centroids of other classes.

The experiment uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model and a controlled comparison against the most similar incorrect class.

## 2. Datasets

Two knowledge bases are evaluated:

| Dataset | Classes | Original KB Documents | Paraphrases |
|---|---:|---:|---:|
| CICIoT2023 | 34 | 34 | 170 |
| Edge-IIoTset | 15 | 15 | 75 |
| **Total** | **49** | **49** | **245** |

The original KB descriptions are evaluated individually. Paraphrases are included when constructing class centroids.

## 3. Methodology

### 3.1 Text Embedding

All original descriptions and paraphrases are converted into dense vector representations using:

`sentence-transformers/all-MiniLM-L6-v2`

The model generates 384-dimensional normalized embeddings.

### 3.2 Class Centroid Construction

For each class, a centroid is calculated by averaging the embeddings of its original description and paraphrases.

The resulting centroid is normalized to unit length.

For each evaluated original document, only that original document is excluded from its own class centroid. Its five associated paraphrases remain in the centroid calculation.

Consequently, the true-class centroid contains five paraphrases derived from the evaluated original, whereas each incorrect-class centroid contains the original description and its five paraphrases (six documents in total).

This creates an asymmetry in the centroid construction. Since the evaluated document's paraphrases remain in its true-class centroid, the evaluation does not represent fully independent leave-one-out generalisation. The resulting consistency scores should therefore be interpreted as potentially optimistic estimates of KB semantic separability.

### 3.3 Similarity Calculation

Cosine similarity is calculated between each evaluated original description and every class centroid.

For each document, two similarity scores are recorded:

- **Positive similarity:** Similarity with the centroid of its true class.
- **Negative similarity:** Highest similarity with any incorrect class centroid.

The similarity margin is calculated as:

`Similarity Margin = Positive Similarity - Negative Similarity`

A positive margin indicates that the correct class is more similar than the hardest incorrect class.

A negative margin indicates that an incorrect class has a higher similarity.

## 4. Evaluation Metrics

### 4.1 Mean Positive Similarity

Average similarity between original descriptions and their corresponding class centroids.

Higher values indicate stronger semantic alignment with the correct class.

### 4.2 Mean Negative Similarity

Average similarity between original descriptions and their most similar incorrect class centroids.

Lower values indicate better separation from incorrect classes.

### 4.3 Mean Similarity Margin

Average difference between positive and negative similarity scores.

A larger positive margin indicates better semantic separation.

### 4.4 ROC-AUC

ROC-AUC measures how well positive similarity scores are separated from negative similarity scores.

- Positive samples: True-class similarity scores.
- Negative samples: Hardest incorrect-class similarity scores.

A higher ROC-AUC indicates better discrimination between correct and incorrect class similarities.

### 4.5 Pairwise Detection Rate

The pairwise detection rate measures the percentage of evaluated documents for which:

`Positive Similarity > Negative Similarity`

### 4.6 Nearest-Centroid Accuracy

This measures the percentage of original descriptions assigned to their correct class based on the highest centroid similarity.

In this experiment, nearest-centroid accuracy and pairwise detection rate are mathematically equivalent because the negative score is defined as the highest-scoring incorrect class.

## 5. Experimental Results

### 5.1 CICIoT2023

| Metric | Result |
|---|---:|
| Original documents evaluated | 34 |
| Number of classes | 34 |
| Mean positive similarity | 0.8340 |
| Mean negative similarity | 0.7583 |
| Mean similarity margin | 0.0757 |
| ROC-AUC | 0.7699 |
| Pairwise detection rate | 73.53% |
| Nearest-centroid accuracy | 73.53% |

**Observation:**

CICIoT2023 demonstrates moderate semantic separation between correct and incorrect classes.

The relatively smaller mean similarity margin indicates considerable semantic overlap between certain attack categories.

The primary confusions occur between DDoS and DoS categories, including HTTP, SYN, TCP and UDP flood attacks.

Recon-OSScan and Recon-PortScan also exhibit semantic similarity.

### 5.2 Edge-IIoTset

| Metric | Result |
|---|---:|
| Original documents evaluated | 15 |
| Number of classes | 15 |
| Mean positive similarity | 0.8648 |
| Mean negative similarity | 0.6718 |
| Mean similarity margin | 0.1930 |
| ROC-AUC | 0.9778 |
| Pairwise detection rate | 93.33% |
| Nearest-centroid accuracy | 93.33% |

**Observation:**

Edge-IIoTset demonstrates stronger semantic separation than CICIoT2023 in this controlled experiment.

The larger mean similarity margin indicates better distinction between correct and incorrect class centroids.

The primary confusion occurs between OS_Fingerprinting and Port_Scanning.

## 6. Comparative Analysis

| Metric | CICIoT2023 | Edge-IIoTset |
|---|---:|---:|
| ROC-AUC | 0.7699 | 0.9778 |
| Mean Similarity Margin | 0.0757 | 0.1930 |
| Pairwise Detection Rate | 73.53% | 93.33% |

Edge-IIoTset demonstrates stronger semantic consistency in this experiment.

CICIoT2023 contains several semantically overlapping attack categories, particularly between DDoS and DoS families.

These findings suggest that class descriptions and paraphrases should preserve distinguishing attack characteristics to improve semantic separation.

## 7. Limitations

1. The evaluation uses only 34 original CICIoT2023 descriptions and 15 original Edge-IIoTset descriptions.
2. The experiment evaluates KB descriptions rather than real network traffic samples.
3. The negative examples are selected as the most similar incorrect class, making the evaluation a hard-negative comparison.
4. Paraphrases are included in centroid construction and are not independently evaluated.
5. The evaluation has an asymmetric centroid construction. For each evaluated original document, its five associated paraphrases remain in its true-class centroid, while incorrect-class centroids contain all six documents (one original and five paraphrases). Since these paraphrases originate from the evaluated document, the results may overestimate KB semantic separability and should not be interpreted as independent leave-one-out generalisation performance.
6. ROC-AUC values should not be interpreted as real-world attack detection or poisoning detection accuracy.
7. No universal similarity threshold is established by this experiment.

Therefore, the results demonstrate controlled semantic consistency rather than generalizable real-world detection performance.

## 8. Reproduction

Activate the project's Python virtual environment and run:

```bash
python -m scripts.evaluate_consistency
```

The evaluation uses:

- `data/kb/kb_ciciot2023.jsonl`
- `data/kb/kb_edgeiiotset.jsonl`
- Available dataset-specific paraphrase JSONL files
- `sentence-transformers/all-MiniLM-L6-v2`

The script generates the following outputs:

```text
results/
└── consistency_evaluation/
    ├── consistency_scores.csv
    └── consistency_summary.json
```

### Output Files

**consistency_scores.csv**

Contains document-level evaluation results, including true labels, most similar incorrect labels, similarity scores, similarity margins and nearest-centroid assignments.

**consistency_summary.json**

Contains dataset-level evaluation metrics, including ROC-AUC, pairwise detection rate, nearest-centroid accuracy and mean similarity scores.

## 9. Conclusion

The experiment demonstrates that the KB descriptions exhibit measurable semantic consistency across both datasets.

Edge-IIoTset achieves stronger semantic separation than CICIoT2023 in the controlled evaluation.

The findings also highlight the importance of distinguishing closely related attack categories when constructing KB descriptions and paraphrases.

Further evaluation using independently curated descriptions, unseen samples and controlled poisoning scenarios is required before making claims about real-world poisoning detection effectiveness.