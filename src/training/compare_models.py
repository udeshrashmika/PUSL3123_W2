"""Consolidated validation comparison of all five CNN models."""

import hashlib
import json
import math

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from .train import METRIC_NAMES, get_manifest_hashes
from .run_experiment import (
    EXPERIMENTS,
    get_experiment_details,
    verify_baseline_compatibility
)

MODELS = (
    "baseline",
    "dropout",
    "batchnorm",
    "augmentation",
    "class_weighted"
)

DISPLAY_NAMES = {
    "baseline": "Baseline",
    "dropout": "Dropout",
    "batchnorm": "BatchNorm",
    "augmentation": "Augmentation",
    "class_weighted": "Class Weighted"
}

VALIDATION_SUPPORT = [
    799, 87, 820, 1443, 993, 966, 634
]

NEW_CHECKPOINT_HASHES = {
    "augmentation":
        "1b9c1a4727be29abacfc7711cfc076344da892b7d000db14b6e0011286a55a44",

    "class_weighted":
        "752ac4adf4a9eb9d8e1cb71e52e0b504bccaea5b3bbd578602afad27a57dd5c5"
}


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def check_metric(actual, expected, name):
    if not math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-8,
        abs_tol=1e-8
    ):
        raise RuntimeError(
            f"Metric mismatch: {name}: "
            f"{actual} != {expected}"
        )


def get_results_path(model_name):

    if model_name == "baseline":
        return RESULTS_DIR / "baseline"

    return RESULTS_DIR / "ablation" / model_name


def audit_model(model_name, expected_hashes, manifest_hashes):

    directory = get_results_path(model_name)
    evaluation = directory / "evaluation"

    config = load_json(
        directory / "training_config.json"
    )

    summary = load_json(
        directory / "training_summary.json"
    )

    report = load_json(
        evaluation / "evaluation_summary.json"
    )

    history = pd.read_csv(
        directory / "history.csv"
    )

    # Verify shared experimental configuration

    assert config["training_config"] == json.loads(
        json.dumps(asdict(CONFIG))
    )

    assert config["manifest_sha256"] == manifest_hashes

    assert config["training_images"] == 22967
    assert config["validation_images"] == 5742
    assert config["class_names"] == list(CLASS_NAMES)

    for item in (config, summary, report):

        assert item["model_name"] == model_name
        assert item["run_type"] == "full"

    if model_name == "baseline":

        assert config["experiment_details"] == {}

    else:

        assert config["experiment_details"] == (
            get_experiment_details(EXPERIMENTS[model_name])
        )

    # Verify epoch history

    assert summary["epochs_completed"] == CONFIG.epochs
    assert len(history) == CONFIG.epochs

    assert history["epoch"].tolist() == list(
        range(1, CONFIG.epochs + 1)
    )

    assert (history["training_samples"] == 22967).all()
    assert (history["validation_samples"] == 5742).all()

    assert np.isfinite(
        history.select_dtypes(include="number").to_numpy()
    ).all()

    best_row = history.loc[
        history["validation_macro_f1"].idxmax()
    ]

    best_epoch = int(best_row["epoch"])

    assert best_epoch == summary["best_epoch"]
    assert best_epoch == report["selected_epoch"]

    assert report["partition"] == "validation"
    assert report["num_samples"] == 5742
    assert report["class_names"] == list(CLASS_NAMES)

    assert summary["test_dataset_used"] is False
    assert report["test_dataset_used"] is False

    metrics = report["metrics"]

    for metric in METRIC_NAMES:

        check_metric(
            metrics[metric],
            best_row[f"validation_{metric}"],
            f"{model_name}/{metric}"
        )

    check_metric(
        metrics["macro_f1"],
        summary["best_validation_macro_f1"],
        "best_macro_f1"
    )

    # Verify confusion matrix

    matrix_frame = pd.read_csv(
        evaluation / "confusion_matrix.csv",
        index_col=0
    )

    assert matrix_frame.index.tolist() == list(CLASS_NAMES)
    assert matrix_frame.columns.tolist() == list(CLASS_NAMES)

    matrix = matrix_frame.to_numpy()

    assert matrix.shape == (7, 7)
    assert np.isfinite(matrix).all()
    assert (matrix >= 0).all()
    assert (matrix == matrix.astype(int)).all()

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = np.diag(matrix)

    assert support.tolist() == VALIDATION_SUPPORT
    assert matrix.sum() == 5742

    precision = np.divide(
        correct,
        predicted,
        out=np.zeros(7, dtype=float),
        where=predicted > 0
    )

    recall = correct / support

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(7, dtype=float),
        where=(precision + recall) > 0
    )

    derived_metrics = {
        "accuracy": correct.sum() / matrix.sum(),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "weighted_f1": np.average(f1, weights=support)
    }

    for metric, value in derived_metrics.items():

        check_metric(
            metrics[metric],
            value,
            f"{model_name}/matrix/{metric}"
        )

    # Verify saved per-class classification metrics

    class_report = pd.read_csv(
        evaluation / "classification_report.csv",
        index_col=0
    )

    per_class = []

    for index, class_name in enumerate(CLASS_NAMES):

        row = class_report.loc[class_name]

        check_metric(row["precision"], precision[index], class_name)
        check_metric(row["recall"], recall[index], class_name)
        check_metric(row["f1-score"], f1[index], class_name)

        assert int(row["support"]) == int(support[index])

        per_class.append({
            "model": model_name,
            "class_name": class_name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index])
        })

    # Verify locally available checkpoints

    checkpoint = (
        CHECKPOINT_DIR
        / model_name
        / "best_model.pth"
    )

    checkpoint_verified = False

    if checkpoint.is_file():

        assert sha256(checkpoint) == expected_hashes[model_name]

        checkpoint_verified = True

    elif model_name in NEW_CHECKPOINT_HASHES:

        raise FileNotFoundError(
            f"Member 3 checkpoint missing: {checkpoint}"
        )

    comparison_row = {
        "model": model_name,
        "selected_epoch": best_epoch,
        "epochs_completed": CONFIG.epochs,
        "training_images": 22967,
        "validation_images": 5742,
        **metrics,
        "correct_predictions": int(correct.sum()),
        "incorrect_predictions": int(
            matrix.sum() - correct.sum()
        ),
        "trainable_parameters": config["trainable_parameters"],
        "checkpoint_verified_locally": checkpoint_verified
    }

    print(f"{model_name.upper()}: RESULTS VERIFIED")

    print(
        "Checkpoint:",
        "VERIFIED"
        if checkpoint_verified
        else "NOT AVAILABLE LOCALLY"
    )

    return comparison_row, per_class, history


def generate_charts(comparison, per_class, histories, output):

    names = [
        DISPLAY_NAMES[name]
        for name in comparison["model"]
    ]

    for metric, title in (
        ("accuracy", "Validation Accuracy"),
        ("macro_f1", "Validation Macro F1"),
        ("loss", "Validation Loss")
    ):

        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(names, comparison[metric])

        ax.bar_label(bars, fmt="%.4f", padding=3)

        ax.set_title(title)
        ax.set_ylabel(metric.replace("_", " ").title())

        if metric != "loss":
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(
                0,
                comparison[metric].max() * 1.20
            )

        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            output / f"validation_{metric}_comparison.png",
            dpi=200
        )

        plt.close(fig)

    # Macro F1 across all training epochs

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, history in histories.items():

        ax.plot(
            history["epoch"],
            history["validation_macro_f1"],
            label=DISPLAY_NAMES[name]
        )

    ax.set_title("Validation Macro F1 Across Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output / "macro_f1_epoch_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Per-class comparison

    pivot = per_class.pivot(
        index="class_name",
        columns="model",
        values="f1_score"
    ).reindex(
        index=list(CLASS_NAMES),
        columns=list(MODELS)
    )

    pivot.columns = [
        DISPLAY_NAMES[name] for name in pivot.columns
    ]

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 7)
    )

    ax.set_title("Per-Class Validation F1 Comparison")
    ax.set_ylabel("F1 Score")
    ax.set_xlabel("Expression")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)

    ax.figure.tight_layout()

    ax.figure.savefig(
        output / "per_class_f1_comparison.png",
        dpi=200
    )

    plt.close(ax.figure)


def main():

    print("=" * 65)
    print("MEMBER 3 - FIVE-MODEL COMPARISON")
    print("=" * 65)

    verify_baseline_compatibility()

    manifest_hashes = get_manifest_hashes()

    member2 = load_json(
        RESULTS_DIR
        / "comparison"
        / "member2"
        / "comparison_summary.json"
    )

    assert member2["manifest_sha256"] == manifest_hashes

    expected_hashes = {
        **member2["checkpoint_sha256"],
        **NEW_CHECKPOINT_HASHES
    }

    destination = RESULTS_DIR / "comparison" / "final"

    if destination.exists():
        raise FileExistsError(destination)

    rows = []
    class_rows = []
    histories = {}

    for name in MODELS:

        row, per_class, history = audit_model(
            name,
            expected_hashes,
            manifest_hashes
        )

        rows.append(row)
        class_rows.extend(per_class)
        histories[name] = history

    comparison = pd.DataFrame(rows)
    per_class = pd.DataFrame(class_rows)

    baseline = comparison.loc[
        comparison["model"] == "baseline"
    ].iloc[0]

    for metric in METRIC_NAMES:

        if metric != "loss":

            comparison[f"{metric}_difference_pp"] = (
                comparison[metric] - baseline[metric]
            ) * 100

    # Highest full-precision Macro F1.
    # Exact ties retain the earlier model in MODELS.

    ranking = comparison.sort_values(
        "macro_f1",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1)
    )

    candidate = ranking.iloc[0]

    summary = {
        "models_verified": list(MODELS),
        "epochs_per_model": CONFIG.epochs,
        "total_completed_epochs": int(
            comparison["epochs_completed"].sum()
        ),
        "training_images": 22967,
        "validation_images": 5742,
        "selection_metric": "validation_macro_f1",
        "tie_break": "earlier model in declared model order",
        "highest_validation_macro_f1_model": candidate["model"],
        "highest_validation_macro_f1": float(candidate["macro_f1"]),
        "highest_validation_accuracy_model": (
            comparison.loc[
                comparison["accuracy"].idxmax(),
                "model"
            ]
        ),
        "manifest_sha256": manifest_hashes,
        "expected_checkpoint_sha256": expected_hashes,
        "locally_verified_checkpoints": comparison.loc[
            comparison["checkpoint_verified_locally"],
            "model"
        ].tolist(),
        "final_group_model_selected": False,
        "test_dataset_used": False,
        "audit_performed_model_inference": False,
        "statistical_significance_established": False
    }

    # Stage reports to prevent incomplete final outputs

    with TemporaryDirectory(
        prefix="five_model_comparison_",
        dir=destination.parent
    ) as temp_dir:

        staging = Path(temp_dir) / "final"
        staging.mkdir()

        comparison.to_csv(
            staging / "model_comparison.csv",
            index=False
        )

        ranking.to_csv(
            staging / "model_ranking.csv",
            index=False
        )

        per_class.to_csv(
            staging / "per_class_comparison.csv",
            index=False
        )

        generate_charts(
            comparison,
            per_class,
            histories,
            staging
        )

        (staging / "comparison_summary.json").write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        assert len(list(staging.iterdir())) == 9

        if destination.exists():
            raise FileExistsError(destination)

        staging.rename(destination)

    print("\n===== FINAL VALIDATION RANKING =====")

    print(
        ranking[[
            "rank",
            "model",
            "accuracy",
            "macro_f1",
            "loss",
            "selected_epoch"
        ]].to_string(index=False)
    )

    print("\n===== COMPARISON SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nOutput:", destination)

    print("\nALL FIVE MODEL RESULTS VERIFIED")
    print("No models retrained.")
    print("No held-out test predictions performed.")
    print("Final model selection remains pending.")


if __name__ == "__main__":
    main()
