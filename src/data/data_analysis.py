from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = PROJECT_ROOT / "results" / "data_analysis"

CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

EXPECTED_SIZE = (48, 48)
EXPECTED_MODE = "L"

sns.set_theme(style="whitegrid")

def validate_structure():

    print("\nValidating dataset structure...")

    for directory in [TRAIN_DIR, TEST_DIR]:

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {directory}"
            )

        actual_classes = {
            folder.name
            for folder in directory.iterdir()
            if folder.is_dir()
        }

        if actual_classes != set(CLASSES):
            raise ValueError(
                f"Unexpected class structure in {directory}: "
                f"{actual_classes}"
            )

        print(f"Verified: {directory.name}")

    print("Dataset structure validation passed.")

def get_image_files(directory):

    return sorted(
        path for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith("._")
    )

def analyse_dataset():

    distribution_records = []
    invalid_records = []
    property_records = []

    datasets = {
        "train": TRAIN_DIR,
        "test": TEST_DIR
    }

    for split, directory in datasets.items():

        print(f"\nAnalysing {split.upper()} dataset...")

        for class_name in CLASSES:

            class_dir = directory / class_name

            image_files = get_image_files(class_dir)

            if not image_files:
                raise ValueError(
                    f"No images found in {class_dir}"
                )

            valid_count = 0
            invalid_count = 0

            properties = Counter()

            for image_path in tqdm(
                image_files,
                desc=f"{split}/{class_name}",
                unit="image"
            ):

                issues = []

                try:

                    with Image.open(image_path) as image:

                        # Decode the complete image
                        image.load()

                        width, height = image.size
                        mode = image.mode
                        image_format = image.format

                        properties[
                            (width, height, mode, image_format)
                        ] += 1

                        if image.size != EXPECTED_SIZE:
                            issues.append(
                                f"Unexpected size: {image.size}"
                            )

                        if mode != EXPECTED_MODE:
                            issues.append(
                                f"Unexpected mode: {mode}"
                            )

                except Exception as error:

                    issues.append(
                        f"Image decoding error: {error}"
                    )

                if issues:

                    invalid_count += 1

                    invalid_records.append({
                        "split": split,
                        "class": class_name,
                        "file": image_path.relative_to(
                            PROJECT_ROOT
                        ).as_posix(),
                        "issue": "; ".join(issues)
                    })

                else:

                    valid_count += 1

            distribution_records.append({
                "split": split,
                "class": class_name,
                "total_images": len(image_files),
                "valid_images": valid_count,
                "invalid_images": invalid_count
            })

            for properties_key, count in properties.items():

                width, height, mode, image_format = properties_key

                property_records.append({
                    "split": split,
                    "class": class_name,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": image_format,
                    "count": count
                })

    distribution_df = pd.DataFrame(distribution_records)

    invalid_df = pd.DataFrame(
        invalid_records,
        columns=["split", "class", "file", "issue"]
    )

    properties_df = pd.DataFrame(
        property_records,
        columns=[
            "split",
            "class",
            "width",
            "height",
            "mode",
            "format",
            "count"
        ]
    )

    return distribution_df, invalid_df, properties_df

def calculate_statistics(distribution_df):

    distribution_df = distribution_df.copy()

    split_totals = distribution_df.groupby(
        "split"
    )["total_images"].transform("sum")

    distribution_df["percentage"] = (
        distribution_df["total_images"]
        / split_totals
        * 100
    ).round(2)

    summary_df = distribution_df.groupby(
        "split",
        as_index=False
    )[
        [
            "total_images",
            "valid_images",
            "invalid_images"
        ]
    ].sum()

    print("\nCLASS DISTRIBUTION")
    print("=" * 75)

    print(distribution_df.to_string(index=False))

    print("\nDATASET SUMMARY")
    print("=" * 75)

    print(summary_df.to_string(index=False))

    return distribution_df, summary_df


def analyse_class_imbalance(distribution_df):

    train_df = distribution_df[
        distribution_df["split"] == "train"
    ]

    majority = train_df.loc[
        train_df["total_images"].idxmax()
    ]

    minority = train_df.loc[
        train_df["total_images"].idxmin()
    ]

    imbalance_ratio = (
        majority["total_images"]
        / minority["total_images"]
    )

    imbalance_df = pd.DataFrame([{
        "majority_class": majority["class"],
        "majority_count": majority["total_images"],
        "minority_class": minority["class"],
        "minority_count": minority["total_images"],
        "imbalance_ratio": round(imbalance_ratio, 2)
    }])

    print("\nCLASS IMBALANCE ANALYSIS")
    print("=" * 50)

    print(
        f"Majority class: {majority['class']} "
        f"({majority['total_images']})"
    )

    print(
        f"Minority class: {minority['class']} "
        f"({minority['total_images']})"
    )

    print(
        f"Imbalance ratio: {imbalance_ratio:.2f}:1"
    )

    return imbalance_df

def plot_distribution(distribution_df, split):

    split_df = distribution_df[
        distribution_df["split"] == split
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=split_df,
        x="class",
        y="total_images",
        order=CLASSES,
        color="steelblue",
        ax=ax
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            padding=4,
            fmt="%.0f"
        )

    ax.set_title(
        f"FER2013 {split.capitalize()} Class Distribution",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Facial Expression")
    ax.set_ylabel("Number of Images")

    ax.set_ylim(
        0,
        split_df["total_images"].max() * 1.15
    )

    plt.tight_layout()

    filename = {
        "train": "training_distribution.png",
        "test": "testing_distribution.png"
    }[split]

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Graph saved: {filename}")

def plot_class_comparison(distribution_df):

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=distribution_df,
        x="class",
        y="total_images",
        hue="split",
        order=CLASSES,
        hue_order=["train", "test"],
        palette=["steelblue", "darkorange"],
        ax=ax
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            padding=3,
            fontsize=8,
            fmt="%.0f"
        )

    ax.set_title(
        "FER2013 Training and Testing Distribution",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Facial Expression")
    ax.set_ylabel("Number of Images")

    ax.set_ylim(
        0,
        distribution_df["total_images"].max() * 1.15
    )

    ax.legend(title="Dataset Split")

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "class_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Graph saved: class_comparison.png")

def save_results(
    distribution_df,
    summary_df,
    invalid_df,
    properties_df,
    imbalance_df
):

    reports = {
        "class_distribution.csv": distribution_df,
        "dataset_summary.csv": summary_df,
        "invalid_images.csv": invalid_df,
        "image_properties.csv": properties_df,
        "class_imbalance.csv": imbalance_df
    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

        print(f"Report saved: {filename}")

def main():

    print("=" * 75)
    print("FER2013 DATASET ANALYSIS")
    print("PUSL3123 - AI AND MACHINE LEARNING")
    print("=" * 75)

    validate_structure()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    distribution_df, invalid_df, properties_df = (
        analyse_dataset()
    )

    distribution_df, summary_df = (
        calculate_statistics(distribution_df)
    )

    imbalance_df = analyse_class_imbalance(
        distribution_df
    )

    plot_distribution(
        distribution_df,
        "train"
    )

    plot_distribution(
        distribution_df,
        "test"
    )

    plot_class_comparison(
        distribution_df
    )

    save_results(
        distribution_df,
        summary_df,
        invalid_df,
        properties_df,
        imbalance_df
    )

    total_images = distribution_df[
        "total_images"
    ].sum()

    total_valid = distribution_df[
        "valid_images"
    ].sum()

    total_invalid = distribution_df[
        "invalid_images"
    ].sum()

    print("\n" + "=" * 75)
    print("FINAL ANALYSIS SUMMARY")
    print("=" * 75)

    print(f"Total images: {total_images}")
    print(f"Valid images: {total_valid}")
    print(f"Invalid images: {total_invalid}")
    print(f"Results directory: {OUTPUT_DIR}")

    if total_invalid == 0:

        print(
            "\nAll images passed the configured validation checks."
        )

    else:

        print(
            "\nWARNING: Some images require further inspection."
        )

    print("\nOriginal dataset files were not modified.")
    print("Dataset analysis completed.")


if __name__ == "__main__":
    main()