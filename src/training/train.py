import argparse
import csv
import hashlib
import json
import time

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn

from .config import (
    CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    CHECKPOINT_DIR,
    PROJECT_ROOT
)

from .engine import (
    set_seed,
    get_device,
    train_one_epoch,
    evaluate_one_epoch
)

from src.data.dataloaders import get_dataloaders

from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters
)

METRIC_NAMES = (
    "loss",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
)

def save_json(path, content):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )

def get_manifest_hashes():

    split_dir = PROJECT_ROOT / "results" / "splits"

    manifest_names = (
        "train_manifest.csv",
        "validation_manifest.csv"
    )

    return {
        name: hashlib.sha256(
            (split_dir / name).read_bytes()
        ).hexdigest()
        for name in manifest_names
    }

def save_history(path, history):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

def fit(
    model,
    model_name,
    train_loader,
    validation_loader,
    config,
    device,
    results_dir,
    checkpoint_dir,
    training_criterion=None,
    max_batches=None,
    experiment_details=None
):

    results_dir = Path(results_dir)
    checkpoint_dir = Path(checkpoint_dir)

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history_path = results_dir / "history.csv"
    config_path = results_dir / "training_config.json"
    summary_path = results_dir / "training_summary.json"

    checkpoint_path = checkpoint_dir / "best_model.pth"

    output_files = (
        history_path,
        config_path,
        summary_path,
        checkpoint_path
    )

    for path in output_files:

        if path.exists():

            raise FileExistsError(
                f"Existing experiment output: {path}"
            )

    model = model.to(device)

    if training_criterion is None:

        training_criterion = nn.CrossEntropyLoss()

    validation_criterion = nn.CrossEntropyLoss()

    training_criterion = training_criterion.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    total_params, trainable_params = count_parameters(
        model
    )

    run_type = (
        "smoke"
        if max_batches is not None
        else "full"
    )

    run_config = {
        "model_name": model_name,
        "run_type": run_type,
        "training_config": asdict(config),
        "class_names": list(CLASS_NAMES),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_images": len(train_loader.dataset),
        "validation_images": len(validation_loader.dataset),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "manifest_sha256": get_manifest_hashes(),
        "experiment_details": experiment_details or {}
    }

    save_json(config_path, run_config)

    history = []

    best_macro_f1 = -1.0
    best_epoch = None

    training_start = time.perf_counter()

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    print("\n" + "=" * 65)
    print("MODEL TRAINING")
    print("=" * 65)

    print("Model:", model_name)
    print("Run type:", run_type)
    print("Device:", device)
    print("Epochs:", config.epochs)
    print("Batch size:", config.batch_size)
    print("Trainable parameters:", trainable_params)

    for epoch in range(1, config.epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=training_criterion,
            optimizer=optimizer,
            device=device,
            max_batches=max_batches
        )

        validation_metrics = evaluate_one_epoch(
            model=model,
            dataloader=validation_loader,
            criterion=validation_criterion,
            device=device,
            max_batches=max_batches
        )

        if max_batches is None:

            if (
                train_metrics["num_samples"]
                != len(train_loader.dataset)
            ):

                raise RuntimeError(
                    "Incomplete training epoch."
                )

            if (
                validation_metrics["num_samples"]
                != len(validation_loader.dataset)
            ):

                raise RuntimeError(
                    "Incomplete validation epoch."
                )

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        row = {"epoch": epoch}

        for name in METRIC_NAMES:

            row[f"train_{name}"] = train_metrics[name]

            row[f"validation_{name}"] = (
                validation_metrics[name]
            )

        row["training_samples"] = (
            train_metrics["num_samples"]
        )

        row["validation_samples"] = (
            validation_metrics["num_samples"]
        )

        row["epoch_seconds"] = epoch_seconds

        history.append(row)

        save_history(history_path, history)

        print(
            f"\nEpoch {epoch:02d}/{config.epochs}"
        )

        print(
            f"Train Loss: "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Validation Loss: "
            f"{validation_metrics['loss']:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Validation Macro F1: "
            f"{validation_metrics['macro_f1']:.4f}"
        )

        print(
            f"Epoch duration: {epoch_seconds:.2f}s"
        )

        current_f1 = validation_metrics["macro_f1"]

        if current_f1 > best_macro_f1:

            best_macro_f1 = current_f1

            best_epoch = epoch

            checkpoint = {
                "format_version": 1,
                "model_name": model_name,
                "run_type": run_type,
                "epoch": epoch,

                "model_state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor
                    in model.state_dict().items()
                },

                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),

                "class_names": list(CLASS_NAMES),

                "preprocessing": {
                    "image_size": config.image_size,
                    "input_channels": (
                        config.input_channels
                    ),
                    "mean": config.normalization_mean,
                    "std": config.normalization_std
                },

                "training_config": asdict(config),

                "experiment_details": (
                    experiment_details or {}
                ),

                "validation_metrics": {
                    name: validation_metrics[name]
                    for name in METRIC_NAMES
                }
            }

            temporary_path = checkpoint_path.with_suffix(
                ".tmp"
            )

            torch.save(
                checkpoint,
                temporary_path
            )

            temporary_path.replace(checkpoint_path)

            print("Best model checkpoint saved.")

    if device.type == "cuda":

        torch.cuda.synchronize()

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**2
        )

    else:

        peak_memory = None

    summary = {
        "model_name": model_name,
        "run_type": run_type,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "best_epoch_metrics": history[best_epoch - 1],
        "total_training_seconds": (
            time.perf_counter() - training_start
        ),
        "peak_allocated_gpu_memory_mib": peak_memory,
        "test_dataset_used": False
    }

    save_json(summary_path, summary)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation macro F1: "
        f"{best_macro_f1:.4f}"
    )

    print("Checkpoint:", checkpoint_path)

    if peak_memory is not None:

        print(
            f"Peak allocated GPU memory: "
            f"{peak_memory:.2f} MiB"
        )

    return checkpoint_path

def verify_checkpoint(checkpoint_path, run_type):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == "baseline"

    assert checkpoint["run_type"] == run_type

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    restored_model = build_baseline_model()

    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    restored_model.eval()

    with torch.no_grad():

        dummy_input = torch.zeros(
            1, 1, 48, 48
        )

        output = restored_model(dummy_input)

    assert output.shape == (1, 7)

    assert torch.isfinite(output).all().item()

    print("Checkpoint reload: PASSED")

    print("Restored model inference: PASSED")

def main():

    parser = argparse.ArgumentParser(
        description="Train the FER2013 baseline CNN."
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a temporary two-batch integration test."
    )

    args = parser.parse_args()

    config = (
        replace(CONFIG, epochs=1)
        if args.smoke
        else CONFIG
    )

    set_seed(config.random_seed)

    device = get_device()

    train_loader, validation_loader = get_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers
    )

    model = build_baseline_model()

    if args.smoke:
        with TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            checkpoint_path = fit(
                model=model,
                model_name="baseline",
                train_loader=train_loader,
                validation_loader=validation_loader,
                config=config,
                device=device,
                results_dir=temp_path / "results",
                checkpoint_dir=temp_path / "checkpoints",
                max_batches=2
            )

            verify_checkpoint(
                checkpoint_path,
                run_type="smoke"
            )

            print("Temporary training outputs verified.")

        print("\nTRAINING CONTROLLER SMOKE TEST PASSED")

        print("No permanent checkpoint saved.")

    else:

        checkpoint_path = fit(
            model=model,
            model_name="baseline",
            train_loader=train_loader,
            validation_loader=validation_loader,
            config=config,
            device=device,
            results_dir=RESULTS_DIR / "baseline",
            checkpoint_dir=CHECKPOINT_DIR / "baseline"
        )

        verify_checkpoint(
            checkpoint_path,
            run_type="full"
        )

        print("\nBASELINE TRAINING SUCCESSFUL")

    print("Test dataset was not accessed.")


if __name__ == "__main__":

    main()