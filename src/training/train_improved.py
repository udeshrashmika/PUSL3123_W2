import argparse
import hashlib
import json
import time

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn

from src.training.config import (
    CONFIG,
    CLASS_NAMES,
    PROJECT_ROOT,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from src.training.engine import (
    set_seed,
    train_one_epoch,
    evaluate_one_epoch
)

from src.training.train import (
    save_json,
    save_history,
    get_manifest_hashes
)

from src.data.dataloaders import get_dataloaders

from src.data.augmentation import (
    get_training_augmentation,
    get_augmentation_details
)

from src.models.improved_cnn import build_improved_model


# Training configuration

MAX_EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 10
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5
MIN_LEARNING_RATE = 0.000001

MODEL_NAME = "improved"

METRIC_NAMES = (
    "loss",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
)


def verify_dataset():

    config_path = (
        RESULTS_DIR
        / "baseline"
        / "training_config.json"
    )

    with config_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    manifest_hashes = get_manifest_hashes()

    if manifest_hashes != baseline["manifest_sha256"]:

        raise RuntimeError(
            "Dataset manifest fingerprints do not match."
        )

    if baseline["class_names"] != list(CLASS_NAMES):

        raise RuntimeError(
            "Class mapping does not match."
        )

    print("Original dataset manifests: VERIFIED")
    print("Original class mapping: VERIFIED")

    return manifest_hashes


def verify_checkpoint(checkpoint_path, run_type):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == MODEL_NAME
    assert checkpoint["run_type"] == run_type
    assert checkpoint["class_names"] == list(CLASS_NAMES)

    restored_model = build_improved_model()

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

    print("Checkpoint reload: PASSED")
    print("Restored model inference: PASSED")


def train_model(
    config,
    results_dir,
    checkpoint_dir,
    smoke=False
):

    # Require GPU training.

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device("cuda")

    set_seed(config.random_seed)

    manifest_hashes = verify_dataset()

    results_dir = Path(results_dir)

    checkpoint_dir = Path(checkpoint_dir)

    # Protect previous experimental results.

    if results_dir.exists():

        raise FileExistsError(
            f"Results already exist: {results_dir}"
        )

    if checkpoint_dir.exists():

        raise FileExistsError(
            f"Checkpoints already exist: {checkpoint_dir}"
        )

    train_loader, validation_loader = get_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers
    )

    assert len(train_loader.dataset) == 22967
    assert len(validation_loader.dataset) == 5742

    # Apply augmentation only to training images.

    train_loader.dataset.transform = (
        get_training_augmentation()
    )

    model = build_improved_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=0.0,
        threshold_mode="abs",
        min_lr=MIN_LEARNING_RATE
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    checkpoint_path = (
        checkpoint_dir / "best_model.pth"
    )

    run_type = "smoke" if smoke else "full"

    max_batches = 2 if smoke else None

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    experiment_details = {

        "architecture": "Six-layer improved CNN",

        "augmentation": get_augmentation_details(),

        "scheduler": "ReduceLROnPlateau",

        "scheduler_patience": SCHEDULER_PATIENCE,

        "scheduler_factor": SCHEDULER_FACTOR,

        "minimum_learning_rate": MIN_LEARNING_RATE,

        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "selection_metric": "validation_macro_f1"
    }

    training_metadata = {

        "model_name": MODEL_NAME,

        "run_type": run_type,

        "training_config": asdict(config),

        "class_names": list(CLASS_NAMES),

        "total_parameters": total_parameters,

        "trainable_parameters": trainable_parameters,

        "training_images": len(train_loader.dataset),

        "validation_images": len(validation_loader.dataset),

        "device": str(device),

        "gpu": torch.cuda.get_device_name(0),

        "torch_version": str(torch.__version__),

        "cuda_version": torch.version.cuda,

        "manifest_sha256": manifest_hashes,

        "experiment_details": experiment_details,

        "test_dataset_used": False
    }

    save_json(
        results_dir / "training_config.json",
        training_metadata
    )

    history = []

    best_f1 = -1.0

    best_epoch = None

    epochs_without_improvement = 0

    early_stopped = False

    training_start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    print("\n" + "=" * 65)
    print("IMPROVED CNN TRAINING")
    print("=" * 65)

    print("Run type:", run_type)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Maximum epochs:", config.epochs)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)
    print("Optimizer: AdamW")
    print("Data augmentation: Enabled")
    print("Trainable parameters:", trainable_parameters)

    for epoch in range(1, config.epochs + 1):

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=max_batches
        )

        validation_metrics = evaluate_one_epoch(
            model=model,
            dataloader=validation_loader,
            criterion=criterion,
            device=device,
            max_batches=max_batches
        )

        if not smoke:

            assert (
                train_metrics["num_samples"]
                == len(train_loader.dataset)
            )

            assert (
                validation_metrics["num_samples"]
                == len(validation_loader.dataset)
            )

        current_f1 = validation_metrics["macro_f1"]

        scheduler.step(current_f1)

        next_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "next_learning_rate": next_lr
        }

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

        row["epoch_seconds"] = (
            time.perf_counter() - epoch_start
        )

        history.append(row)

        save_history(
            results_dir / "history.csv",
            history
        )

        print(f"\nEpoch {epoch:02d}/{config.epochs}")

        print(
            f"Train Loss: "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_metrics['accuracy']:.2%}"
        )

        print(
            f"Validation Loss: "
            f"{validation_metrics['loss']:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy']:.2%}"
        )

        print(
            f"Validation Macro F1: "
            f"{current_f1:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.8f}"
        )

        print(
            f"Epoch duration: "
            f"{row['epoch_seconds']:.2f}s"
        )

        if next_lr != current_lr:

            print(
                f"Learning rate reduced to {next_lr:.8f}"
            )

        if current_f1 > best_f1:

            best_f1 = current_f1

            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {

                "format_version": 1,

                "model_name": MODEL_NAME,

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

                "scheduler_state_dict": (
                    scheduler.state_dict()
                ),

                "class_names": list(CLASS_NAMES),

                "preprocessing": {
                    "image_size": config.image_size,
                    "input_channels": config.input_channels,
                    "mean": config.normalization_mean,
                    "std": config.normalization_std
                },

                "training_config": asdict(config),

                "experiment_details": experiment_details,

                "validation_metrics": {
                    name: validation_metrics[name]
                    for name in METRIC_NAMES
                }
            }

            temporary_path = (
                checkpoint_path.with_suffix(".tmp")
            )

            torch.save(
                checkpoint,
                temporary_path
            )

            temporary_path.replace(
                checkpoint_path
            )

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "Epochs without improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            early_stopped = True

            print("\nEarly stopping activated.")

            break

    torch.cuda.synchronize()

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    if get_manifest_hashes() != manifest_hashes:

        raise RuntimeError(
            "Dataset manifests changed during training."
        )

    verify_checkpoint(
        checkpoint_path,
        run_type
    )

    checkpoint_sha256 = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()

    summary = {

        "model_name": MODEL_NAME,

        "run_type": run_type,

        "epochs_completed": len(history),

        "best_epoch": best_epoch,

        "best_validation_macro_f1": best_f1,

        "best_epoch_metrics": history[best_epoch - 1],

        "early_stopped": early_stopped,

        "total_training_seconds": (
            time.perf_counter() - training_start
        ),

        "peak_allocated_gpu_memory_mib": peak_memory,

        "checkpoint_sha256": checkpoint_sha256,

        "test_dataset_used": False
    }

    save_json(
        results_dir / "training_summary.json",
        summary
    )

    print("\n" + "=" * 65)
    print("IMPROVED CNN TRAINING COMPLETED")
    print("=" * 65)

    print("Completed epochs:", len(history))

    print("Best epoch:", best_epoch)

    print(
        f"Best validation accuracy: "
        f"{history[best_epoch - 1]['validation_accuracy']:.2%}"
    )

    print(
        f"Best validation Macro F1: {best_f1:.4f}"
    )

    print(
        f"Peak GPU memory: {peak_memory:.2f} MiB"
    )

    print("Checkpoint:", checkpoint_path)

    print("Checkpoint SHA-256:", checkpoint_sha256)

    print("Dataset manifests unchanged.")

    print("Test dataset was not accessed.")

    return checkpoint_path


def main():

    parser = argparse.ArgumentParser(
        description="Train the improved FER2013 CNN."
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a temporary two-batch training test."
    )

    args = parser.parse_args()

    config = replace(
        CONFIG,
        epochs=1 if args.smoke else MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        optimizer="AdamW",
        device="cuda"
    )

    if args.smoke:

        with TemporaryDirectory() as directory:

            temporary_path = Path(directory)

            train_model(
                config=config,
                results_dir=temporary_path / "results",
                checkpoint_dir=temporary_path / "checkpoints",
                smoke=True
            )

        print("\nIMPROVED CNN SMOKE TEST PASSED")

        print("No permanent checkpoint saved.")

    else:

        train_model(
            config=config,
            results_dir=RESULTS_DIR / "improved",
            checkpoint_dir=CHECKPOINT_DIR / "improved"
        )

        print("\nIMPROVED CNN FULL TRAINING SUCCESSFUL")


if __name__ == "__main__":

    main()