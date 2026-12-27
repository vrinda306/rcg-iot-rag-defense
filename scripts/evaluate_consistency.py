import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

from src.retrieval.retrieve import KB_DIR, MODEL_NAME, REPO_ROOT


OUT_DIR = REPO_ROOT / "results" / "consistency_evaluation"
DATASETS = ["ciciot2023", "edgeiiotset"]


def load_docs(dataset):
    """Load original KB descriptions and their paraphrases."""
    files = [KB_DIR / f"kb_{dataset}.jsonl"]
    files += sorted(KB_DIR.glob(f"paraphrases_{dataset}_*.jsonl"))

    docs = []

    for path in files:
        with open(path, encoding="utf-8-sig") as f:
            docs.extend(
                json.loads(line)
                for line in f
                if line.strip()
            )

    return docs


def evaluate_dataset(dataset, model):
    """Evaluate consistency of original descriptions against class centroids."""

    all_docs = load_docs(dataset)

    original_path = KB_DIR / f"kb_{dataset}.jsonl"

    with open(original_path, encoding="utf-8-sig") as f:
        original_docs = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    labels = sorted({doc["label"] for doc in all_docs})
    label_to_idx = {
        label: index
        for index, label in enumerate(labels)
    }

    print(f"Encoding {len(all_docs)} documents...")

    vectors = model.encode(
        [doc["description"] for doc in all_docs],
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    class_indices = {
        label: [
            index
            for index, doc in enumerate(all_docs)
            if doc["label"] == label
        ]
        for label in labels
    }

    id_to_index = {
        doc["id"]: index
        for index, doc in enumerate(all_docs)
    }

    results = []

    for doc in original_docs:

        doc_idx = id_to_index[doc["id"]]
        true_label = doc["label"]

        centroids = []

        for label in labels:

            indices = class_indices[label]

            # Exclude the evaluated document from its own class centroid.
            if label == true_label:
                indices = [
                    index
                    for index in indices
                    if index != doc_idx
                ]

            if not indices:
                raise ValueError(
                    f"No remaining documents for class {label}"
                )

            centroid = vectors[indices].mean(axis=0)

            norm = np.linalg.norm(centroid)

            if norm == 0:
                raise ValueError(
                    f"Zero centroid vector for class {label}"
                )

            centroid /= norm

            centroids.append(centroid)

        centroid_matrix = np.vstack(centroids)

        # Cosine similarities because embeddings and centroids are normalized.
        similarities = vectors[doc_idx] @ centroid_matrix.T

        true_idx = label_to_idx[true_label]

        # Find the most similar incorrect class.
        wrong_scores = similarities.copy()
        wrong_scores[true_idx] = -np.inf

        wrong_idx = int(np.argmax(wrong_scores))
        nearest_idx = int(np.argmax(similarities))

        wrong_label = labels[wrong_idx]
        nearest_label = labels[nearest_idx]

        true_similarity = float(similarities[true_idx])
        wrong_similarity = float(similarities[wrong_idx])

        results.append({
            "dataset": dataset,
            "document_id": doc["id"],
            "true_label": true_label,
            "most_similar_wrong_label": wrong_label,
            "true_class_similarity": true_similarity,
            "wrong_class_similarity": wrong_similarity,
            "similarity_margin": (
                true_similarity - wrong_similarity
            ),
            "nearest_centroid_label": nearest_label,
            "correct_assignment_accepted": (
                nearest_label == true_label
            )
        })

    # Collect similarity scores.
    true_scores = [
        result["true_class_similarity"]
        for result in results
    ]

    wrong_scores = [
        result["wrong_class_similarity"]
        for result in results
    ]

    margins = [
        result["similarity_margin"]
        for result in results
    ]

    # ROC-AUC: true-class similarities are positive scores;
    # hardest incorrect-class similarities are negative scores.
    auc_scores = true_scores + wrong_scores

    auc_labels = (
        [1] * len(true_scores)
        + [0] * len(wrong_scores)
    )

    auc = roc_auc_score(
        auc_labels,
        auc_scores
    )

    # Percentage of documents whose true-class similarity
    # exceeds their most similar incorrect-class similarity.
    pairwise_detection_rate = (
        100 * np.mean(
            np.array(true_scores) > np.array(wrong_scores)
        )
    )

    # Nearest-centroid accuracy is equivalent to pairwise
    # detection rate in this experiment.
    nearest_centroid_accuracy = (
        100 * np.mean([
            result["correct_assignment_accepted"]
            for result in results
        ])
    )

    summary = {
        "dataset": dataset,
        "n_documents": len(results),
        "n_classes": len(labels),

        "mean_positive_similarity": float(
            np.mean(true_scores)
        ),

        "mean_negative_similarity": float(
            np.mean(wrong_scores)
        ),

        "mean_similarity_margin": float(
            np.mean(margins)
        ),

        "roc_auc": float(auc),

        "pairwise_detection_rate_pct": round(
            float(pairwise_detection_rate),
            2
        ),

        "nearest_centroid_accuracy_pct": round(
            float(nearest_centroid_accuracy),
            2
        ),

        "note": (
            "Controlled synthetic relabeling experiment. For each "
            "evaluated original document, only that original is excluded "
            "from its true-class centroid; its five associated paraphrases remain. "
            "Therefore, the true-class centroid contains five documents, "
            "while each incorrect-class centroid contains six documents. "
            "This asymmetric construction may produce optimistic upper-bound "
            "estimates of KB semantic separability and does not represent "
            "independent leave-one-out generalisation. "
            "Negative examples use the most similar incorrect class. "
            "Pairwise detection rate and nearest-centroid accuracy are "
            "equivalent in this setup. Results are not real-world poisoning "
            "detection accuracy."
        )
    }

    return results, summary


def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    all_results = []
    summaries = []

    for dataset in DATASETS:

        print(f"\n{'=' * 60}")
        print(f"Evaluating {dataset}")
        print(f"{'=' * 60}")

        results, summary = evaluate_dataset(
            dataset,
            model
        )

        all_results.extend(results)
        summaries.append(summary)

        print("\nEvaluation summary:")
        print(json.dumps(summary, indent=2))

    # Save detailed document-level results.
    csv_path = OUT_DIR / "consistency_scores.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    # Save dataset-level summary.
    json_path = OUT_DIR / "consistency_summary.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summaries,
            f,
            indent=2
        )

    print(f"\n{'=' * 60}")
    print("CONSISTENCY EVALUATION COMPLETED")
    print(f"{'=' * 60}")

    print(f"Detailed results: {csv_path}")
    print(f"Summary: {json_path}")


if __name__ == "__main__":
    main()