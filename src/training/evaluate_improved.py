import hashlib
import json
import math

import pandas as pd
import torch
import torch.nn as nn

from src.training.config import (
    CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from src.training.engine import (
    set_seed,
    get_device,
    evaluate_one_epoch
)

from src.training.train import (
    get_manifest_hashes,
    METRIC_NAMES
)

from src.training.evaluate import generate_evaluation_reports

from src.data.dataloaders import get_dataloaders

from src.models.improved_cnn import build_improved_model


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    print("=" * 65)
    print("IMPROVED CNN - VALIDATION EVALUATION")
    print("=" * 65)

    result_dir = RESULTS_DIR / "improved"

    output_dir = result_dir / "evaluation"

    checkpoint_path = (
        CHECKPOINT_DIR
        / "improved"
        / "best_model.pth"
    )

    required_files = [
        checkpoint_path,
        result_dir / "history.csv",
        result_dir / "training_config.json",
        result_dir / "training_summary.json"
    ]

    for path in required_files:

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing training output: {path}"
            )

    if output_dir.exists():

        raise FileExistsError(
            f"Evaluation results already exist: {output_dir}"
        )

    run_config = read_json(
        result_dir / "training_config.json"
    )

    training_summary = read_json(
        result_dir / "training_summary.json"
    )

    assert run_config["model_name"] == "improved"

    assert run_config["run_type"] == "full"

    assert training_summary["test_dataset_used"] is False

    assert (
        run_config["manifest_sha256"]
        == get_manifest_hashes()
    )

    print("Dataset manifest integrity: VERIFIED")

    actual_hash = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()

    assert (
        actual_hash
        == training_summary["checkpoint_sha256"]
    )

    print("Checkpoint SHA-256: VERIFIED")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == "improved"

    assert checkpoint["run_type"] == "full"

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    assert (
        checkpoint["epoch"]
        == training_summary["best_epoch"]
    )

    assert checkpoint["preprocessing"] == {

        "image_size": CONFIG.image_size,

        "input_channels": CONFIG.input_channels,

        "mean": CONFIG.normalization_mean,

        "std": CONFIG.normalization_std
    }

    print("Checkpoint metadata: VERIFIED")

    history = pd.read_csv(
        result_dir / "history.csv"
    )

    assert len(history) == (
        training_summary["epochs_completed"]
    )

    best_row = history.loc[
        history["validation_macro_f1"].idxmax()
    ]

    assert int(best_row["epoch"]) == checkpoint["epoch"]

    print("Best epoch selection: VERIFIED")

    set_seed(
        run_config["training_config"]["random_seed"]
    )

    device = get_device()

    model = build_improved_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    model.eval()

    print("\nDevice:", device)

    print("Selected epoch:", checkpoint["epoch"])

    print("Model weights loaded successfully.")

    _, validation_loader = get_dataloaders(
        batch_size=64,
        num_workers=0
    )

    assert len(validation_loader.dataset) == 5742

    print(
        "Validation images:",
        len(validation_loader.dataset)
    )

    print("\nRunning validation inference...")

    metrics = evaluate_one_epoch(
        model=model,
        dataloader=validation_loader,
        criterion=nn.CrossEntropyLoss(),
        device=device
    )

    assert metrics["num_samples"] == 5742

    for name in METRIC_NAMES:

        actual = metrics[name]

        recorded = checkpoint["validation_metrics"][name]

        tolerance = 1e-4 if name == "loss" else 1e-6

        if not math.isclose(
            actual,
            recorded,
            rel_tol=0.0,
            abs_tol=tolerance
        ):

            raise RuntimeError(
                f"Checkpoint metric mismatch: {name}. "
                f"Recorded={recorded}, actual={actual}"
            )

    print("Recorded checkpoint metrics: VERIFIED")

    generate_evaluation_reports(
        metrics=metrics,
        history=history,
        output_dir=output_dir,
        model_name="improved",
        selected_epoch=checkpoint["epoch"],
        run_type="full"
    )

    comparison_path = (
        RESULTS_DIR
        / "comparison"
        / "final"
        / "model_comparison.csv"
    )

    columns = [
        "model",
        "selected_epoch",
        "accuracy",
        "macro_f1",
        "loss",
        "trainable_parameters"
    ]

    comparison = pd.read_csv(
        comparison_path
    )[columns].copy()

    improved_row = pd.DataFrame([{

        "model": "improved",

        "selected_epoch": checkpoint["epoch"],

        "accuracy": metrics["accuracy"],

        "macro_f1": metrics["macro_f1"],

        "loss": metrics["loss"],

        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    }])

    comparison = pd.concat(
        [comparison, improved_row],
        ignore_index=True
    )

    comparison = comparison.sort_values(
        "macro_f1",
        ascending=False
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        range(1, len(comparison) + 1)
    )

    comparison.to_csv(
        output_dir / "six_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("SIX-MODEL VALIDATION COMPARISON")
    print("=" * 65)

    print(
        comparison.to_string(index=False)
    )

    baseline = comparison.loc[
        comparison["model"] == "baseline"
    ].iloc[0]

    accuracy_difference = (
        metrics["accuracy"] - baseline["accuracy"]
    ) * 100

    macro_f1_difference = (
        metrics["macro_f1"] - baseline["macro_f1"]
    ) * 100

    print("\nIMPROVEMENT OVER BASELINE")

    print(
        f"Accuracy: "
        f"{accuracy_difference:+.2f} percentage points"
    )

    print(
        f"Macro F1: "
        f"{macro_f1_difference:+.2f} percentage points"
    )

    assert (
        run_config["manifest_sha256"]
        == get_manifest_hashes()
    )

    print("\n" + "=" * 65)
    print("IMPROVED CNN EVALUATION SUCCESSFUL")
    print("=" * 65)

    print("Validation samples:", metrics["num_samples"])

    print(
        f"Validation Accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Validation Macro F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print("Results directory:", output_dir)

    print("Original results were not modified.")

    print("Model retraining performed: NO")

    print("Test dataset accessed: NO")

    print("=" * 65)


if __name__ == "__main__":

    main()