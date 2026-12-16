import argparse
import json
import math

import pandas as pd
import torch
import torch.nn as nn

from .config import (
    CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from .engine import (
    set_seed,
    get_device,
    evaluate_one_epoch
)

from .train import (
    fit,
    METRIC_NAMES,
    get_manifest_hashes
)

from .evaluate import generate_evaluation_reports

from src.data.dataloaders import get_dataloaders

from src.models.dropout_cnn import (
    build_dropout_model,
    DROPOUT_PROBABILITY
)

from src.models.batchnorm_cnn import (
    build_batchnorm_model,
    BATCHNORM_EPS,
    BATCHNORM_MOMENTUM
)

from src.models.baseline_cnn import build_baseline_model

from src.data.augmentation import (
    get_training_augmentation,
    get_augmentation_details
)

from .class_weights import (
    build_weighted_criterion,
    get_class_weight_details
)

EXPERIMENTS = {
    "batchnorm": {
        "builder": build_batchnorm_model,
        "details": {
            "strategy": "batch_normalisation",
            "batchnorm_channels": [32, 64],
            "batchnorm_location": "after_convolution_before_relu",
            "eps": BATCHNORM_EPS,
            "momentum": BATCHNORM_MOMENTUM
        }
    },

    "dropout": {
        "builder": build_dropout_model,
        "details": {
            "strategy": "dropout",
            "dropout_probability": DROPOUT_PROBABILITY,
            "dropout_location": "after_hidden_relu"
        }
    }
}


# Member 3 independent ablation strategies

EXPERIMENTS.update({
    "augmentation": {
        "builder": build_baseline_model,
        "details": get_augmentation_details,
        "training_transform": get_training_augmentation
    },

    "class_weighted": {
        "builder": build_baseline_model,
        "details": get_class_weight_details,
        "training_criterion": build_weighted_criterion
    }
})


def get_experiment_details(experiment):
    """Resolve static or dynamically calculated metadata."""

    details = experiment["details"]

    return details() if callable(details) else details


def prepare_training_components(experiment, device):
    """Apply only the selected training improvement."""

    train_loader, validation_loader = get_dataloaders(
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers
    )

    transform_factory = experiment.get("training_transform")

    if transform_factory is not None:
        train_loader.dataset.transform = transform_factory()

    criterion_factory = experiment.get("training_criterion")

    criterion = (
        criterion_factory(device)
        if criterion_factory is not None
        else nn.CrossEntropyLoss()
    )

    return train_loader, validation_loader, criterion


def verify_baseline_compatibility():

    baseline_config_path = (
        RESULTS_DIR
        / "baseline"
        / "training_config.json"
    )

    baseline_summary_path = (
        RESULTS_DIR
        / "baseline"
        / "evaluation"
        / "evaluation_summary.json"
    )

    if not baseline_config_path.is_file():

        raise FileNotFoundError(
            "Baseline training configuration is missing."
        )

    if not baseline_summary_path.is_file():

        raise FileNotFoundError(
            "Baseline evaluation summary is missing."
        )

    baseline_config = json.loads(
        baseline_config_path.read_text(
            encoding="utf-8"
        )
    )

    baseline_summary = json.loads(
        baseline_summary_path.read_text(
            encoding="utf-8"
        )
    )

    from dataclasses import asdict

    current_config = json.loads(
        json.dumps(asdict(CONFIG))
    )

    if baseline_config["training_config"] != current_config:

        raise RuntimeError(
            "Training configuration differs from baseline."
        )

    if baseline_config["manifest_sha256"] != get_manifest_hashes():

        raise RuntimeError(
            "Dataset manifests differ from baseline."
        )

    assert baseline_config["class_names"] == list(CLASS_NAMES)

    assert baseline_config["run_type"] == "full"

    assert baseline_summary["partition"] == "validation"

    assert baseline_summary["num_samples"] == 5742

    assert baseline_summary["test_dataset_used"] is False

    print("Baseline configuration: VERIFIED")
    print("Dataset manifest fingerprints: MATCHED")
    print("Class mapping: VERIFIED")

    return baseline_summary

def get_experiment_paths(experiment_name):

    results_dir = (
        RESULTS_DIR
        / "ablation"
        / experiment_name
    )

    checkpoint_dir = (
        CHECKPOINT_DIR
        / experiment_name
    )

    return results_dir, checkpoint_dir

def train_experiment(experiment_name):

    verify_baseline_compatibility()

    experiment = EXPERIMENTS[experiment_name]
    details = get_experiment_details(experiment)

    results_dir, checkpoint_dir = get_experiment_paths(
        experiment_name
    )

    protected_paths = (
        results_dir / "history.csv",
        results_dir / "training_config.json",
        results_dir / "training_summary.json",
        checkpoint_dir / "best_model.pth",
        checkpoint_dir / "best_model.tmp",
        results_dir / "evaluation"
    )

    for path in protected_paths:

        if path.exists():

            raise FileExistsError(
                f"Existing experiment output: {path}"
            )

    set_seed(CONFIG.random_seed)

    device = get_device()

    if device.type != "cuda":

        raise RuntimeError(
            "CUDA is required for this experiment."
        )

    train_loader, validation_loader, training_criterion = (
        prepare_training_components(experiment, device)
    )

    assert len(train_loader.dataset) == 22967

    assert len(validation_loader.dataset) == 5742

    model = experiment["builder"]()

    checkpoint_path = fit(
        model=model,
        model_name=experiment_name,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=CONFIG,
        device=device,
        results_dir=results_dir,
        checkpoint_dir=checkpoint_dir,
        training_criterion=training_criterion,
        experiment_details=details
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == experiment_name

    assert checkpoint["run_type"] == "full"

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    assert checkpoint["experiment_details"] == (
        details
    )

    restored_model = experiment["builder"]()

    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    restored_model.eval()

    with torch.no_grad():

        output = restored_model(
            torch.zeros(1, 1, 48, 48)
        )

    assert output.shape == (1, 7)

    assert torch.isfinite(output).all().item()

    print("\nCheckpoint reload: PASSED")

    print("Restored model inference: PASSED")

    print(f"{experiment_name.upper()} TRAINING SUCCESSFUL")

    print("Test dataset was not accessed.")

def evaluate_experiment(experiment_name):

    baseline_summary = verify_baseline_compatibility()

    experiment = EXPERIMENTS[experiment_name]
    details = get_experiment_details(experiment)

    results_dir, checkpoint_dir = get_experiment_paths(
        experiment_name
    )

    output_dir = results_dir / "evaluation"

    checkpoint_path = (
        checkpoint_dir / "best_model.pth"
    )

    history_path = results_dir / "history.csv"

    config_path = results_dir / "training_config.json"

    summary_path = results_dir / "training_summary.json"

    required_paths = (
        checkpoint_path,
        history_path,
        config_path,
        summary_path
    )

    for path in required_paths:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required training output missing: {path}"
            )

    if output_dir.exists():

        raise FileExistsError(
            f"Evaluation directory already exists: {output_dir}"
        )

    run_config = json.loads(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    training_summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    assert run_config["model_name"] == experiment_name

    assert run_config["run_type"] == "full"

    assert run_config["manifest_sha256"] == (
        get_manifest_hashes()
    )

    assert training_summary["epochs_completed"] == CONFIG.epochs

    assert training_summary["test_dataset_used"] is False

    assert run_config["experiment_details"] == (
        details
    )

    history = pd.read_csv(history_path)

    assert len(history) == CONFIG.epochs

    assert history["epoch"].tolist() == list(
        range(1, CONFIG.epochs + 1)
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == experiment_name

    assert checkpoint["run_type"] == "full"

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    assert checkpoint["epoch"] == (
        training_summary["best_epoch"]
    )

    assert checkpoint["experiment_details"] == (
        details
    )

    assert checkpoint["preprocessing"] == {
        "image_size": CONFIG.image_size,
        "input_channels": CONFIG.input_channels,
        "mean": CONFIG.normalization_mean,
        "std": CONFIG.normalization_std
    }

    from dataclasses import asdict

    assert checkpoint["training_config"] == asdict(CONFIG)

    device = get_device()

    model = experiment["builder"]()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    model.eval()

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

    recorded_metrics = checkpoint["validation_metrics"]

    for name in METRIC_NAMES:

        if not math.isclose(
            metrics[name],
            recorded_metrics[name],
            rel_tol=1e-5,
            abs_tol=1e-6
        ):

            raise RuntimeError(
                f"Checkpoint metric mismatch: {name}"
            )

    print("\nCheckpoint validation metrics: VERIFIED")

    evaluation_summary = generate_evaluation_reports(
        metrics=metrics,
        history=history,
        output_dir=output_dir,
        model_name=experiment_name,
        selected_epoch=checkpoint["epoch"]
    )

    save_comparison(
        experiment_name,
        baseline_summary,
        evaluation_summary,
        output_dir
    )

    print(
        f"\n{experiment_name.upper()} "
        "EVALUATION SUCCESSFUL"
    )

    print("Test dataset was not accessed.")

def save_comparison(
    experiment_name,
    baseline_summary,
    experiment_summary,
    output_dir
):

    baseline_metrics = baseline_summary["metrics"]

    experiment_metrics = experiment_summary["metrics"]

    rows = []

    for name in METRIC_NAMES:

        baseline_value = baseline_metrics[name]

        experiment_value = experiment_metrics[name]

        difference = (
            experiment_value - baseline_value
        )

        rows.append({
            "metric": name,
            "baseline": baseline_value,
            "experiment": experiment_value,
            "difference": difference,
            "difference_percentage_points": (
                difference * 100
                if name != "loss"
                else None
            )
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        output_dir / "baseline_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print(
        f"BASELINE VS {experiment_name.upper()}"
    )

    print("=" * 65)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    baseline_f1 = baseline_metrics["macro_f1"]

    experiment_f1 = experiment_metrics["macro_f1"]

    improvement = (
        experiment_f1 - baseline_f1
    ) * 100

    print(
        "\nMacro F1 difference:",
        f"{improvement:+.2f} percentage points"
    )

    print("Saved: baseline_comparison.csv")

def main():

    parser = argparse.ArgumentParser(
        description="Run controlled ablation experiments."
    )

    parser.add_argument(
        "--experiment",
        required=True,
        choices=tuple(EXPERIMENTS.keys())
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=("train", "evaluate")
    )

    args = parser.parse_args()

    if args.stage == "train":

        train_experiment(args.experiment)

    else:

        evaluate_experiment(args.experiment)


if __name__ == "__main__":

    main()