import random

from itertools import islice

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from .config import NUM_CLASSES

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():

    if torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")

def calculate_metrics(y_true, y_pred):

    labels = list(range(NUM_CLASSES))

    return {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0
            )
        )
    }

def run_epoch(
    model,
    dataloader,
    criterion,
    device,
    optimizer=None,
    max_batches=None
):

    training = optimizer is not None

    model.train(training)

    if not isinstance(criterion, nn.CrossEntropyLoss):

        raise TypeError(
            "This engine expects CrossEntropyLoss."
        )

    if criterion.reduction != "mean":

        raise ValueError(
            "CrossEntropyLoss reduction must be mean."
        )

    if max_batches is not None and max_batches < 1:

        raise ValueError(
            "max_batches must be positive."
        )

    criterion = criterion.to(device)

    total_loss = 0.0
    total_loss_weight = 0.0

    total_samples = 0

    all_labels = []
    all_predictions = []

    batches = iter(dataloader)

    if max_batches is not None:

        batches = islice(batches, max_batches)

    for images, labels in batches:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        batch_size = labels.size(0)

        if labels.min().item() < 0:

            raise ValueError("Invalid negative label.")

        if labels.max().item() >= NUM_CLASSES:

            raise ValueError("Invalid class label.")

        if training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs = model(images)

            if outputs.shape != (
                batch_size,
                NUM_CLASSES
            ):

                raise ValueError(
                    f"Unexpected output shape: {outputs.shape}"
                )

            loss = criterion(outputs, labels)

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                loss.backward()

                optimizer.step()

        predictions = outputs.detach().argmax(dim=1)

        if criterion.weight is None:

            loss_weight = float(batch_size)

        else:

            loss_weight = float(
                criterion.weight[labels].sum().item()
            )

        total_loss += loss.item() * loss_weight

        total_loss_weight += loss_weight

        total_samples += batch_size

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

    if total_samples == 0 or total_loss_weight <= 0:

        raise RuntimeError(
            "No valid samples processed."
        )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / total_loss_weight
    )

    metrics["num_samples"] = total_samples

    metrics["y_true"] = all_labels

    metrics["y_pred"] = all_predictions

    return metrics

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    max_batches=None
):

    return run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        max_batches=max_batches
    )

def evaluate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
    max_batches=None
):

    return run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=None,
        max_batches=max_batches
    )