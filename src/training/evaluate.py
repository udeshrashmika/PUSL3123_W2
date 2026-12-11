import argparse
import json
import math

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from .config import (
    CONFIG,
    CLASS_NAMES,
    NUM_CLASSES,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from .engine import (
    get_device,
    calculate_metrics,
    evaluate_one_epoch
)

from .train import (
    METRIC_NAMES,
    get_manifest_hashes
)

from src.data.dataloaders import get_dataloaders

from src.models.baseline_cnn import build_baseline_model

LABELS = list(range(NUM_CLASSES))

sns.set_theme(style="whitegrid")

def plot_training_curves(history, output_dir):

    curves = (
        ("loss", "Loss", "loss_curves.png"),
        ("accuracy", "Accuracy", "accuracy_curves.png"),
        ("macro_f1", "Macro F1-score", "macro_f1_curves.png")
    )

    for metric, ylabel, filename in curves:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            history["epoch"],
            history[f"train_{metric}"],
            label="Training",
            linewidth=2
        )

        ax.plot(
            history["epoch"],
            history[f"validation_{metric}"],
            label="Validation",
            linewidth=2
        )

        ax.set_title(
            f"Training and Validation {ylabel}"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)

        if metric != "loss":
            ax.set_ylim(0, 1)

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / filename,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {filename}")

def save_confusion_matrix(
    y_true,
    y_pred,
    output_dir
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.index.name = "Actual"

    matrix_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        matrix_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Validation Confusion Matrix")

    ax.set_xlabel("Predicted Expression")
    ax.set_ylabel("Actual Expression")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved: confusion_matrix.csv")
    print("Saved: confusion_matrix.png")

    return matrix

def save_classification_report(
    y_true,
    y_pred,
    output_dir
):

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv",
        index_label="class_or_average"
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0
    )

    (output_dir / "classification_report.txt").write_text(
        report_text,
        encoding="utf-8"
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 65)
    print(report_text)

    print("Saved: classification_report.csv")
    print("Saved: classification_report.txt")


def generate_evaluation_reports(
    metrics,
    history,
    output_dir,
    model_name,
    selected_epoch,
    run_type="full"
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filenames = (
        "loss_curves.png",
        "accuracy_curves.png",
        "macro_f1_curves.png",
        "confusion_matrix.csv",
        "confusion_matrix.png",
        "classification_report.csv",
        "classification_report.txt",
        "evaluation_summary.json"
    )

    for filename in filenames:

        if (output_dir / filename).exists():

            raise FileExistsError(
                f"Existing evaluation output: {filename}"
            )

    y_true = metrics["y_true"]
    y_pred = metrics["y_pred"]

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Prediction and label counts do not match."
        )

    if len(y_true) != metrics["num_samples"]:

        raise ValueError(
            "Unexpected evaluation sample count."
        )

    if not y_true:

        raise ValueError(
            "No evaluation predictions available."
        )

    if not set(y_true + y_pred).issubset(LABELS):

        raise ValueError(
            "Unexpected expression class label."
        )

    plot_training_curves(
        history,
        output_dir
    )

    matrix = save_confusion_matrix(
        y_true,
        y_pred,
        output_dir
    )

    assert matrix.shape == (
        NUM_CLASSES,
        NUM_CLASSES
    )

    assert matrix.sum() == len(y_true)

    save_classification_report(
        y_true,
        y_pred,
        output_dir
    )

    summary = {
        "model_name": model_name,
        "run_type": run_type,
        "partition": (
            "validation"
            if run_type == "full"
            else "synthetic_smoke"
        ),
        "selected_epoch": int(selected_epoch),
        "num_samples": len(y_true),
        "class_names": list(CLASS_NAMES),
        "metrics": {
            name: float(metrics[name])
            for name in METRIC_NAMES
        },
        "test_dataset_used": False
    }

    with (
        output_dir / "evaluation_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nEVALUATION SUMMARY")
    print("=" * 65)

    for name in METRIC_NAMES:

        print(
            f"{name}: {metrics[name]:.6f}"
        )

    print("Evaluated samples:", len(y_true))

    print("Saved: evaluation_summary.json")

    return summary

def evaluate_baseline():

    result_dir = RESULTS_DIR / "baseline"

    checkpoint_path = (
        CHECKPOINT_DIR
        / "baseline"
        / "best_model.pth"
    )

    history_path = result_dir / "history.csv"

    config_path = result_dir / "training_config.json"

    summary_path = result_dir / "training_summary.json"

    for path in (
        checkpoint_path,
        history_path,
        config_path,
        summary_path
    ):

        if not path.is_file():

            raise FileNotFoundError(
                f"Training output missing: {path}"
            )

    run_config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    training_summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    if run_config["run_type"] != "full":

        raise ValueError(
            "A complete training run is required."
        )

    if run_config["manifest_sha256"] != get_manifest_hashes():

        raise ValueError(
            "Dataset manifest fingerprints changed."
        )

    history = pd.read_csv(history_path)

    expected_epochs = int(
        run_config["training_config"]["epochs"]
    )

    assert len(history) == expected_epochs

    assert training_summary["epochs_completed"] == (
        expected_epochs
    )

    device = get_device()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == "baseline"

    assert checkpoint["run_type"] == "full"

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    assert checkpoint["epoch"] == training_summary["best_epoch"]

    expected_preprocessing = {
        "image_size": CONFIG.image_size,
        "input_channels": CONFIG.input_channels,
        "mean": CONFIG.normalization_mean,
        "std": CONFIG.normalization_std
    }

    assert checkpoint["preprocessing"] == (
        expected_preprocessing
    )

    model = build_baseline_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    print("=" * 65)
    print("BASELINE MODEL EVALUATION")
    print("=" * 65)

    print("Device:", device)
    print("Selected epoch:", checkpoint["epoch"])

    print("Checkpoint loaded successfully.")

    _, validation_loader = get_dataloaders(
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers
    )

    assert len(validation_loader.dataset) == 5742

    metrics = evaluate_one_epoch(
        model=model,
        dataloader=validation_loader,
        criterion=nn.CrossEntropyLoss(),
        device=device
    )

    assert metrics["num_samples"] == 5742

    recorded_f1 = checkpoint[
        "validation_metrics"
    ]["macro_f1"]

    if not math.isclose(
        metrics["macro_f1"],
        recorded_f1,
        abs_tol=1e-6
    ):

        raise RuntimeError(
            "Reloaded model macro F1 differs from "
            "the recorded checkpoint result. "
            "Investigate before reporting."
        )

    print("Checkpoint validation Macro F1: VERIFIED")

    generate_evaluation_reports(
        metrics=metrics,
        history=history,
        output_dir=result_dir / "evaluation",
        model_name="baseline",
        selected_epoch=checkpoint["epoch"]
    )

    print("\nBASELINE EVALUATION SUCCESSFUL")

    print("Test dataset was not accessed.")


def smoke_test():

    print("=" * 65)
    print("EVALUATION MODULE SMOKE TEST")
    print("=" * 65)

    y_true = list(range(NUM_CLASSES)) * 2

    y_pred = y_true.copy()

    y_pred[0] = 1
    y_pred[1] = 0

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    metrics["loss"] = 0.5
    metrics["num_samples"] = len(y_true)

    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred

    history = pd.DataFrame({
        "epoch": [1, 2],
        "train_loss": [1.8, 1.2],
        "validation_loss": [1.9, 1.3],
        "train_accuracy": [0.3, 0.5],
        "validation_accuracy": [0.25, 0.45],
        "train_macro_f1": [0.25, 0.45],
        "validation_macro_f1": [0.2, 0.4]
    })

    assert math.isclose(
        metrics["accuracy"],
        12 / 14
    )

    with TemporaryDirectory() as temp_dir:

        output_dir = Path(temp_dir)

        generate_evaluation_reports(
            metrics=metrics,
            history=history,
            output_dir=output_dir,
            model_name="synthetic_test",
            selected_epoch=2,
            run_type="smoke"
        )

        expected_files = (
            "loss_curves.png",
            "accuracy_curves.png",
            "macro_f1_curves.png",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "classification_report.csv",
            "classification_report.txt",
            "evaluation_summary.json"
        )

        for filename in expected_files:

            path = output_dir / filename

            assert path.is_file()
            assert path.stat().st_size > 0

            print(f"VERIFIED: {filename}")

        matrix = pd.read_csv(
            output_dir / "confusion_matrix.csv",
            index_col=0
        )

        assert matrix.shape == (7, 7)

        assert matrix.to_numpy().sum() == 14

        assert matrix.to_numpy().trace() == 12

        print("\nConfusion matrix validation: PASSED")

    print("\n" + "=" * 65)
    print("ALL EVALUATION MODULE TESTS PASSED")
    print("Synthetic data used only.")
    print("No permanent evaluation files saved.")
    print("No model training performed.")
    print("Test dataset was not accessed.")
    print("=" * 65)

def main():

    parser = argparse.ArgumentParser(
        description="FER2013 model evaluation"
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Test evaluation report generation."
    )

    args = parser.parse_args()

    if args.smoke:

        smoke_test()

    else:

        evaluate_baseline()


if __name__ == "__main__":

    main()