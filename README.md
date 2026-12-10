
# Facial Expression Recognition Using Deep Learning

PUSL3123 - AI and Machine Learning
Assessment W2

## Project Overview

This project investigates facial expression classification
using convolutional neural networks and the FER2013 dataset.

The complete group project aims to integrate a trained CNN
with a real-time webcam application.

## Current Development Status

The Member 1 data pipeline and baseline CNN architecture
have passed initial functional and GPU integration tests.

Model training, ablation experiments and webcam integration
are not yet completed.

## Project Structure

PUSL3123_W2/
    data/
        train/
        test/
    src/
        data/
            data_analysis.py
            dataset.py
            preprocessing.py
            dataloaders.py
        models/
            baseline_cnn.py
    results/
        data_analysis/
        splits/
    docs/
        member1.md
    tests/
    requirements-member1.txt
    README.md
    .gitignore

## Dataset Setup

Use the FER2013 dataset provided through the university DLE.

Extract the original training and testing partitions into:

- data/train/
- data/test/

Each partition contains seven expression class directories.

The dataset is excluded from Git version control.

## Dataset Summary

| Partition | Images |
|-----------|-------:|
| Training | 22967 |
| Validation | 5742 |
| Testing | 7178 |
| Total | 35887 |

The training and validation partitions were generated from
the original training dataset using stratified splitting.

Validation ratio: 20%
Random seed: 42

The original testing partition is reserved for evaluation.

## Environment Setup

Verified development environment:

- Windows
- Python 3.14.6
- PyTorch 2.14.1+cu130
- Torchvision 0.29.1+cu130
- CUDA 13.0
- NVIDIA RTX 3050 6GB Laptop GPU

Create a Python virtual environment:

    python -m venv .venv

Activate the environment using PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the verified CUDA-enabled PyTorch versions:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

Install the remaining dependencies:

    python -m pip install -r requirements-member1.txt --extra-index-url https://download.pytorch.org/whl/cu130

The recorded dependency versions are specific to the
verified development environment.

Other platforms and hardware may require compatible
PyTorch builds.

## Data Pipeline

To reproduce the dataset analysis:

    python src/data/data_analysis.py

To reproduce the stratified dataset partitions:

    python src/data/dataset.py

Existing verified manifests should be reused for all
controlled experiments.

## Baseline CNN

Inspect the baseline CNN architecture:

    python src/models/baseline_cnn.py

Architecture summary:

- Input: 1 x 48 x 48
- Two convolutional layers
- Two max-pooling layers
- Two fully connected layers
- Seven output logits
- Trainable parameters: 1,199,495

## Module Interfaces

DataLoaders:

    from src.data.dataloaders import get_dataloaders

    train_loader, validation_loader = get_dataloaders()

Baseline model:

    from src.models.baseline_cnn import build_baseline_model

    model = build_baseline_model()

## Verification

Initial integration checks passed:

- DataLoader integration
- CNN model creation
- GPU forward pass
- Cross-entropy loss calculation
- Gradient calculation
- Validation forward pass

No optimizer updates or full model training were performed.

## Known Limitations

- Duplicate image content has not been audited.
- Subject-level independence has not been established.
- Dataset labels have not been independently validated.
- Full-epoch training has not been tested.
- Model classification accuracy has not been established.
- Test dataset predictions have not been generated.

Facial expression classifications must not be interpreted
as definitive assessments of a person's emotional state.

## Academic Integrity

This documentation is a technical development handover,
not the final coursework report.
