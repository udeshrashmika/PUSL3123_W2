"""Final held-out evaluation of the frozen selected FER2013 model."""

import hashlib
import json
import math

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from .config import (
    CONFIG,
    CLASS_NAMES,
    PROJECT_ROOT,
    RESULTS_DIR
)

from .engine import (
    get_device,
    set_seed,
    evaluate_one_epoch
)

from .train import (
    METRIC_NAMES,
    get_manifest_hashes
)

from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters
)

from src.data.test_dataset import (
    EXPECTED_TEST_COUNTS,
    EXPECTED_TEST_IMAGES,
    get_test_dataloader
)


EXPECTED_CHECKPOINT_SHA256 = (
    "10e8fa2b089adb412cea1a2709a708a73b"
    "e89608eef19cc081ccf695bb98832e"
)

EXPECTED_TEST_INVENTORY_SHA256 = (
    "00fe84c33bbf08f5c8419807a3896c91a"
    "f32dd2b587849cc10c144652e5e3868"
)


def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, content):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )


def verify_metric(actual, expected):

    assert math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-8,
        abs_tol=1e-8
    )


def load_selected_model(device):
    """Restore only the original frozen baseline checkpoint."""

    selection_path = (
        RESULTS_DIR / "selection" / "final_model.json"
    )

    selection = load_json(selection_path)

    assert selection["selection_frozen"] is True
    assert selection["selected_model"] == "baseline"
    assert selection["selected_epoch"] == 11

    assert selection["selection_metric"] == (
        "validation_macro_f1"
    )

    assert selection["selection_partition"] == "validation"

    assert selection["test_dataset_used"] is False

    assert selection["class_names"] == list(CLASS_NAMES)

    assert get_manifest_hashes() == (
        selection["manifest_sha256"]
    )

    comparison_path = (
        RESULTS_DIR
        / "comparison"
        / "final"
        / "comparison_summary.json"
    )

    assert sha256(comparison_path) == (
        selection["comparison_summary_sha256"]
    )

    assert selection["checkpoint_relative_path"] == (
        "checkpoints/baseline/best_model.pth"
    )

    checkpoint_path = (
        PROJECT_ROOT
        / selection["checkpoint_relative_path"]
    )

    fingerprint = sha256(checkpoint_path)

    assert fingerprint == EXPECTED_CHECKPOINT_SHA256

    assert fingerprint == (
        selection["expected_checkpoint_sha256"]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == "baseline"
    assert checkpoint["run_type"] == "full"
    assert checkpoint["epoch"] == 11

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    assert checkpoint["preprocessing"]["image_size"] == 48

    assert checkpoint["preprocessing"]["input_channels"] == 1

    assert tuple(
        checkpoint["preprocessing"]["mean"]
    ) == (0.5,)

    assert tuple(
        checkpoint["preprocessing"]["std"]
    ) == (0.5,)

    for metric in METRIC_NAMES:

        verify_metric(
            checkpoint["validation_metrics"][metric],
            selection["validation_metrics"][metric]
        )

    model = build_baseline_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    assert count_parameters(model) == (
        1199495, 1199495
    )

    model = model.to(device)

    model.eval()

    model.requires_grad_(False)

    return model, selection, checkpoint_path


def generate_test_reports(
    metrics,
    selection,
    output
):

    labels = list(range(len(CLASS_NAMES)))

    y_true = metrics["y_true"]
    y_pred = metrics["y_pred"]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    assert matrix.shape == (7, 7)
    assert matrix.sum() == EXPECTED_TEST_IMAGES

    expected_support = [
        EXPECTED_TEST_COUNTS[name]
        for name in CLASS_NAMES
    ]

    assert matrix.sum(axis=1).tolist() == expected_support

    correct_predictions = int(np.trace(matrix))

    verify_metric(
        metrics["accuracy"],
        correct_predictions / EXPECTED_TEST_IMAGES
    )

    matrix_frame = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_frame.index.name = "Actual"

    matrix_frame.to_csv(
        output / "confusion_matrix.csv"
    )

    # Confusion matrix visualisation

    fig, ax = plt.subplots(figsize=(9, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45
    )

    ax.set_title(
        "Final Held-out Test Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        output / "confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # Classification report

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0
    )

    verify_metric(
        report["macro avg"]["f1-score"],
        metrics["macro_f1"]
    )

    verify_metric(
        report["macro avg"]["precision"],
        metrics["macro_precision"]
    )

    verify_metric(
        report["macro avg"]["recall"],
        metrics["macro_recall"]
    )

    verify_metric(
        report["weighted avg"]["f1-score"],
        metrics["weighted_f1"]
    )

    report_frame = pd.DataFrame(report).transpose()

    report_frame.index.name = "class_or_average"

    report_frame.to_csv(
        output / "classification_report.csv"
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0
    )

    (output / "classification_report.txt").write_text(
        report_text,
        encoding="utf-8"
    )

    # Compare validation and independent test results

    rows = []

    for metric in METRIC_NAMES:

        validation_value = (
            selection["validation_metrics"][metric]
        )

        test_value = metrics[metric]

        difference = test_value - validation_value

        rows.append({
            "metric": metric,
            "validation": validation_value,
            "test": test_value,
            "difference": difference,
            "difference_percentage_points": (
                difference * 100
                if metric != "loss"
                else None
            )
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        output / "validation_vs_test.csv",
        index=False
    )

    # Per-class test F1 chart

    scores = [
        report[name]["f1-score"]
        for name in CLASS_NAMES
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(CLASS_NAMES, scores)

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    ax.set_title(
        "Final Model - Per-Class Test F1"
    )

    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output / "per_class_f1.png",
        dpi=200
    )

    plt.close(fig)

    print("\n===== TEST CLASSIFICATION REPORT =====")
    print(report_text)

    print("\n===== VALIDATION VS TEST =====")
    print(comparison.to_string(index=False))

    return correct_predictions


def main():

    print("=" * 65)
    print("MEMBER 3 - FINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    destination = RESULTS_DIR / "test"

    if destination.exists():

        raise FileExistsError(
            "Existing test evaluation must not be overwritten."
        )

    set_seed(CONFIG.random_seed)

    device = get_device()

    assert device.type == "cuda"

    print("Device:", torch.cuda.get_device_name(0))

    selection_path = (
        RESULTS_DIR / "selection" / "final_model.json"
    )

    comparison_path = (
        RESULTS_DIR
        / "comparison"
        / "final"
        / "comparison_summary.json"
    )

    selection_hash = sha256(selection_path)
    comparison_hash = sha256(comparison_path)

    model, selection, checkpoint_path = (
        load_selected_model(device)
    )

    checkpoint_hash = sha256(checkpoint_path)

    print("Frozen model selection: VERIFIED")
    print("Original baseline checkpoint: VERIFIED")
    print("Checkpoint epoch: 11")
    print("Model parameters: 1199495")

    test_loader = get_test_dataloader(
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers
    )

    inventory_hash = (
        test_loader.dataset.get_inventory_sha256()
    )

    assert inventory_hash == (
        EXPECTED_TEST_INVENTORY_SHA256
    )

    assert len(test_loader.dataset) == 7178
    assert len(test_loader) == 113

    assert test_loader.dataset.class_counts == (
        EXPECTED_TEST_COUNTS
    )

    print("Test dataset inventory: VERIFIED")
    print("Test images:", len(test_loader.dataset))
    print("Test batches:", len(test_loader))

    # Preserve model parameters during evaluation

    original_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }

    criterion = nn.CrossEntropyLoss()

    assert criterion.weight is None

    print("\n===== RUNNING FINAL TEST INFERENCE =====")

    with torch.inference_mode():

        metrics = evaluate_one_epoch(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device
        )

    torch.cuda.synchronize()

    assert metrics["num_samples"] == 7178

    assert len(metrics["y_true"]) == 7178
    assert len(metrics["y_pred"]) == 7178

    expected_labels = [
        label
        for _, label in test_loader.dataset.samples
    ]

    assert metrics["y_true"] == expected_labels

    assert all(
        0 <= prediction < len(CLASS_NAMES)
        for prediction in metrics["y_pred"]
    )

    for metric in METRIC_NAMES:

        assert math.isfinite(metrics[metric])

        if metric != "loss":

            assert 0 <= metrics[metric] <= 1

    assert metrics["loss"] >= 0

    print("All 7178 test predictions: VERIFIED")

    # Verify that no model parameters changed

    assert model.training is False

    for name, tensor in model.state_dict().items():

        assert torch.equal(
            original_state[name],
            tensor.detach().cpu()
        )

    print("Model parameters unchanged: VERIFIED")

    # Protect all existing research records

    assert sha256(selection_path) == selection_hash

    assert sha256(comparison_path) == comparison_hash

    assert sha256(checkpoint_path) == checkpoint_hash

    assert get_manifest_hashes() == (
        selection["manifest_sha256"]
    )

    print("Frozen research records unchanged: VERIFIED")

    # Stage reports before publishing final outputs

    with TemporaryDirectory(
        prefix="final_test_",
        dir=RESULTS_DIR
    ) as temporary:

        staging = Path(temporary) / "test"

        staging.mkdir()

        correct_predictions = generate_test_reports(
            metrics,
            selection,
            staging
        )

        summary = {
            "model_name": "baseline",
            "model_role": [
                "baseline",
                "final_selected_model"
            ],
            "run_type": "full",
            "partition": "test",
            "selected_epoch": 11,
            "selection_metric": "validation_macro_f1",
            "selection_metric_value": (
                selection["selection_metric_value"]
            ),
            "num_samples": 7178,
            "correct_predictions": correct_predictions,
            "incorrect_predictions": (
                7178 - correct_predictions
            ),
            "class_names": list(CLASS_NAMES),
            "class_counts": EXPECTED_TEST_COUNTS,
            "metrics": {
                name: metrics[name]
                for name in METRIC_NAMES
            },
            "validation_metrics": (
                selection["validation_metrics"]
            ),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "checkpoint_sha256": checkpoint_hash,
            "selection_record_sha256": selection_hash,
            "comparison_summary_sha256": comparison_hash,
            "manifest_sha256": get_manifest_hashes(),
            "test_inventory_sha256": inventory_hash,
            "test_dataset_used": True,
            "test_predictions_generated": 7178,
            "test_evaluation_completed": True,
            "model_retrained": False,
            "model_selection_changed": False,
            "model_parameters_changed": False,
            "statistical_significance_established": False
        }

        save_json(
            staging / "evaluation_summary.json",
            summary
        )

        assert load_json(
            staging / "evaluation_summary.json"
        ) == summary

        assert len(list(staging.iterdir())) == 7

        if destination.exists():

            raise FileExistsError(destination)

        staging.rename(destination)

    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST EVALUATION COMPLETED")
    print("=" * 65)

    print("Selected model: baseline")
    print("Selected epoch: 11")

    for name in METRIC_NAMES:

        print(f"{name}: {metrics[name]:.6f}")

    print("Test samples: 7178")
    print("Correct predictions:", correct_predictions)

    print(
        "Incorrect predictions:",
        7178 - correct_predictions
    )

    print("Model retrained: NO")
    print("Model selection changed: NO")
    print("Output:", destination)
    print("=" * 65)


if __name__ == "__main__":

    main()
