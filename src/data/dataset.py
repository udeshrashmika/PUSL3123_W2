from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = PROJECT_ROOT / "results" / "splits"

CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

RANDOM_SEED = 42
VALIDATION_RATIO = 0.20

EXPECTED_TRAIN_IMAGES = 28709

def load_samples():

    print("\nLoading training dataset...")

    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(
            f"Training directory not found: {TRAIN_DIR}"
        )

    actual_classes = {
        folder.name
        for folder in TRAIN_DIR.iterdir()
        if folder.is_dir()
    }

    if actual_classes != set(CLASSES):
        raise ValueError(
            "Unexpected training class structure."
        )

    records = []

    for class_name in CLASSES:

        class_directory = TRAIN_DIR / class_name
        label = CLASS_TO_IDX[class_name]

        image_files = sorted(
            path
            for path in class_directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.name.startswith("._")
        )

        if not image_files:
            raise ValueError(
                f"No images found: {class_name}"
            )

        for image_path in image_files:

            records.append({
                "image_path": image_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),

                "class_name": class_name,
                "label": label
            })

        print(
            f"{class_name:10}: "
            f"{len(image_files)} images"
        )

    samples = pd.DataFrame(records)

    if len(samples) != EXPECTED_TRAIN_IMAGES:
        raise ValueError(
            f"Unexpected training image count: {len(samples)}"
        )

    print(f"\nTotal training images: {len(samples)}")

    return samples

def create_split(samples):

    print("\nCreating stratified dataset split...")

    train_df, validation_df = train_test_split(
        samples,
        test_size=VALIDATION_RATIO,
        random_state=RANDOM_SEED,
        stratify=samples["label"],
        shuffle=True
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"

    train_df = train_df.sort_values(
        "image_path"
    ).reset_index(drop=True)

    validation_df = validation_df.sort_values(
        "image_path"
    ).reset_index(drop=True)

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(validation_df)}")

    return train_df, validation_df


def verify_split(samples, train_df, validation_df):

    print("\nVerifying dataset partitions...")

    original_paths = set(samples["image_path"])
    train_paths = set(train_df["image_path"])
    validation_paths = set(validation_df["image_path"])

    overlap = train_paths.intersection(
        validation_paths
    )

    if overlap:
        raise ValueError(
            "Training and validation paths overlap."
        )

    if train_paths.union(validation_paths) != original_paths:
        raise ValueError(
            "Some original image paths are missing."
        )

    if len(train_paths) != len(train_df):
        raise ValueError(
            "Duplicate paths in training partition."
        )

    if len(validation_paths) != len(validation_df):
        raise ValueError(
            "Duplicate paths in validation partition."
        )

    if len(train_df) + len(validation_df) != len(samples):
        raise ValueError(
            "Dataset split count mismatch."
        )

    for partition in [train_df, validation_df]:

        if set(partition["label"]) != set(CLASS_TO_IDX.values()):
            raise ValueError(
                "A partition is missing one or more classes."
            )

    print("File path overlap: 0")
    print("Missing images: 0")
    print("All seven classes preserved.")
    print("Dataset partition verification passed.")


def create_split_summary(train_df, validation_df):

    records = []

    for class_name in CLASSES:

        train_count = int(
            (train_df["class_name"] == class_name).sum()
        )

        validation_count = int(
            (
                validation_df["class_name"] == class_name
            ).sum()
        )

        total = train_count + validation_count

        records.append({
            "class_name": class_name,
            "label": CLASS_TO_IDX[class_name],
            "training_images": train_count,
            "validation_images": validation_count,
            "total_images": total
        })

    summary = pd.DataFrame(records)

    print("\nCLASS DISTRIBUTION")
    print("=" * 75)
    print(summary.to_string(index=False))

    return summary


def save_results(train_df, validation_df, summary):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = pd.concat(
        [train_df, validation_df],
        ignore_index=True
    )

    class_mapping = pd.DataFrame([
        {
            "class_name": class_name,
            "label": label
        }
        for class_name, label in CLASS_TO_IDX.items()
    ])

    configuration = pd.DataFrame([{
        "random_seed": RANDOM_SEED,
        "validation_ratio": VALIDATION_RATIO,
        "training_ratio": 1 - VALIDATION_RATIO,
        "total_training_source_images":
            EXPECTED_TRAIN_IMAGES
    }])

    reports = {
        "train_manifest.csv": train_df,
        "validation_manifest.csv": validation_df,
        "split_manifest.csv": manifest,
        "split_summary.csv": summary,
        "class_mapping.csv": class_mapping,
        "split_config.csv": configuration
    }

    # Protect previously saved experimental partitions
    for filename, dataframe in reports.items():

        path = OUTPUT_DIR / filename

        if path.exists():

            expected = dataframe.to_csv(
                index=False,
                lineterminator="\n"
            )

            existing = path.read_text(
                encoding="utf-8"
            )

            if existing != expected:
                raise FileExistsError(
                    f"Existing report differs: {path}"
                )

    for filename, dataframe in reports.items():

        path = OUTPUT_DIR / filename

        if not path.exists():

            dataframe.to_csv(
                path,
                index=False,
                encoding="utf-8",
                lineterminator="\n"
            )

            print(f"Saved: {filename}")

        else:
            print(f"Verified existing: {filename}")


def main():

    print("=" * 75)
    print("FER2013 DATASET PARTITIONING")
    print("PUSL3123 - AI AND MACHINE LEARNING")
    print("=" * 75)

    samples = load_samples()

    train_df, validation_df = create_split(
        samples
    )

    verify_split(
        samples,
        train_df,
        validation_df
    )

    summary = create_split_summary(
        train_df,
        validation_df
    )

    save_results(
        train_df,
        validation_df,
        summary
    )

    print("\n" + "=" * 75)
    print("FINAL DATASET SPLIT SUMMARY")
    print("=" * 75)

    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(validation_df)}")

    print(
        f"Total development images: "
        f"{len(train_df) + len(validation_df)}"
    )

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Results directory: {OUTPUT_DIR}")

    print("\nOriginal test dataset was not accessed.")
    print("Original images were not modified.")
    print("Dataset splitting completed successfully.")


if __name__ == "__main__":
    main()