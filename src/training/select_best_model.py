"""Freeze final model selection using validation results only."""

import json
import math
import hashlib

from pathlib import Path

from .config import (
    CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from .train import get_manifest_hashes

from .compare_models import (
    MODELS,
    get_results_path
)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def main():

    print("=" * 65)
    print("MEMBER 3 - FINAL MODEL SELECTION")
    print("=" * 65)

    comparison_path = (
        RESULTS_DIR
        / "comparison"
        / "final"
        / "comparison_summary.json"
    )

    comparison = load_json(comparison_path)

    # TEST 1: Verify selection protocol

    assert comparison["models_verified"] == list(MODELS)

    assert comparison["selection_metric"] == (
        CONFIG.selection_metric
    )

    assert CONFIG.selection_metric == (
        "validation_macro_f1"
    )

    assert comparison["total_completed_epochs"] == 100

    assert comparison["test_dataset_used"] is False

    assert comparison["tie_break"] == (
        "earlier model in declared model order"
    )

    print("TEST 1 PASSED: Selection protocol")

    # TEST 2: Verify dataset manifests

    manifest_hashes = get_manifest_hashes()

    assert manifest_hashes == comparison["manifest_sha256"]

    print("TEST 2 PASSED: Dataset manifest integrity")

    # TEST 3: Read validation metrics for all models

    candidates = []

    for model_name in MODELS:

        report = load_json(
            get_results_path(model_name)
            / "evaluation"
            / "evaluation_summary.json"
        )

        assert report["model_name"] == model_name
        assert report["partition"] == "validation"
        assert report["run_type"] == "full"
        assert report["num_samples"] == 5742
        assert report["class_names"] == list(CLASS_NAMES)
        assert report["test_dataset_used"] is False

        score = report["metrics"]["macro_f1"]

        assert math.isfinite(score)
        assert 0 <= score <= 1

        candidates.append({
            "model": model_name,
            "selected_epoch": report["selected_epoch"],
            "validation_metrics": report["metrics"]
        })

    print("TEST 3 PASSED: All five validation reports")

    # TEST 4: Rank using full-precision Macro F1.
    # Python sorting is stable for exact ties.

    ranking = sorted(
        candidates,
        key=lambda item: item["validation_metrics"]["macro_f1"],
        reverse=True
    )

    print("\n===== MODEL RANKING =====")

    for rank, candidate in enumerate(ranking, 1):

        print(
            f"{rank}. {candidate['model']:<18}"
            f"{candidate['validation_metrics']['macro_f1']:.12f}"
        )

    selected = ranking[0]

    model_name = selected["model"]

    selected_score = selected[
        "validation_metrics"
    ]["macro_f1"]

    assert model_name == comparison[
        "highest_validation_macro_f1_model"
    ]

    assert math.isclose(
        selected_score,
        comparison["highest_validation_macro_f1"],
        rel_tol=1e-12,
        abs_tol=1e-12
    )

    print("\nTEST 4 PASSED: Final ranking consistency")

    # TEST 5: Verify selected checkpoint identity

    checkpoint = (
        CHECKPOINT_DIR
        / model_name
        / "best_model.pth"
    )

    expected_hash = comparison[
        "expected_checkpoint_sha256"
    ][model_name]

    checkpoint_verified = False

    if checkpoint.is_file():

        assert sha256(checkpoint) == expected_hash

        checkpoint_verified = True

        print("Selected checkpoint: VERIFIED")

    else:

        print("Selected checkpoint: NOT AVAILABLE LOCALLY")

        print("Restore original checkpoint before test evaluation.")

    print("TEST 5 PASSED: Expected checkpoint identity recorded")

    # TEST 6: Freeze selection record

    selection = {
        "selected_model": model_name,
        "selected_epoch": selected["selected_epoch"],
        "selection_metric": CONFIG.selection_metric,
        "selection_metric_value": selected_score,
        "selection_partition": "validation",
        "tie_break": "earlier model in declared model order",
        "selection_frozen": True,
        "validation_metrics": selected["validation_metrics"],
        "candidate_ranking": ranking,
        "class_names": list(CLASS_NAMES),
        "preprocessing": {
            "image_size": CONFIG.image_size,
            "input_channels": CONFIG.input_channels,
            "mean": list(CONFIG.normalization_mean),
            "std": list(CONFIG.normalization_std)
        },
        "checkpoint_relative_path": (
            f"checkpoints/{model_name}/best_model.pth"
        ),
        "expected_checkpoint_sha256": expected_hash,
        "checkpoint_verified_at_selection": checkpoint_verified,
        "manifest_sha256": manifest_hashes,
        "comparison_summary_sha256": sha256(comparison_path),
        "test_dataset_used": False,
        "held_out_evaluation_completed": False
    }

    destination = (
        RESULTS_DIR
        / "selection"
        / "final_model.json"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Exclusive creation prevents overwriting the selection.

    with destination.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4,
            allow_nan=False
        )

    restored = load_json(destination)

    assert restored == selection

    print("TEST 6 PASSED: Selection record saved")

    print("\n" + "=" * 65)
    print("FINAL MODEL SELECTION COMPLETED")
    print("=" * 65)

    print("Selected model:", model_name)
    print("Selected epoch:", selected["selected_epoch"])
    print("Validation Macro F1:", selected_score)

    print(
        "Checkpoint verified locally:",
        checkpoint_verified
    )

    print("Selection frozen: YES")
    print("Held-out test dataset used: NO")
    print("Output:", destination)
    print("=" * 65)


if __name__ == "__main__":

    main()
