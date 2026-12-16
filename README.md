# Facial Expression Recognition Using Deep Learning

**Module:** PUSL3123 - Artificial Intelligence and Machine Learning

**Assessment:** W2

**Dataset:** FER2013

**Framework:** PyTorch

## 1. Project Overview

This project investigates facial expression classification using
convolutional neural networks and the FER2013 dataset.

The project includes dataset preparation, baseline CNN development,
controlled ablation experiments, final model selection, held-out
evaluation and planned real-time webcam integration.

The system classifies seven facial expression categories.
These classifications must not be interpreted as reliable
measurements of a person's internal emotional state.

## 2. Current Development Status

| Component | Status |
|---|---|
| Dataset analysis and preparation | Completed |
| Stratified development split | Completed |
| Image preprocessing | Completed |
| Baseline CNN architecture | Completed |
| Reusable training and evaluation pipeline | Completed |
| Baseline training | Completed |
| Dropout experiment | Completed |
| Batch normalisation experiment | Completed |
| Data augmentation experiment | Completed |
| Class-weighted loss experiment | Completed |
| Five-model comparison | Completed |
| Final model selection | Completed |
| Held-out test evaluation | Completed |
| Automated regression testing | 25 passed, 1 deferred |
| Real-time webcam integration | Pending |
| Final coursework report and video | Pending |

## 3. Group Responsibilities

| Member | Responsibilities | Development status |
|---|---|---|
| Member 1 | Dataset analysis, preprocessing, DataLoaders and baseline architecture | Completed |
| Member 2 | Training engine, baseline training, dropout and batch normalisation | Completed |
| Member 3 | Augmentation, class weighting, model comparison, selection and test evaluation | Completed |
| Member 4 | Real-time face detection and webcam classification | Pending |

### Individual Documentation

- [Member 1 documentation](docs/member1.md)
- [Member 2 documentation](docs/member2.md)
- [Member 3 documentation](docs/member3.md)

All members contribute to the final coursework report and presentation.

## 4. Project Structure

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
                augmentation.py
                test_dataset.py
            models/
                baseline_cnn.py
                dropout_cnn.py
                batchnorm_cnn.py
            training/
                config.py
                engine.py
                train.py
                evaluate.py
                run_experiment.py
                class_weights.py
                compare_models.py
                select_best_model.py
                evaluate_test.py
        checkpoints/
            baseline/
            dropout/
            batchnorm/
            augmentation/
            class_weighted/
        results/
            data_analysis/
            splits/
            baseline/
            ablation/
                dropout/
                batchnorm/
                augmentation/
                class_weighted/
            comparison/
                member2/
                final/
            selection/
            test/
        docs/
            member1.md
            member2.md
            member3.md
        tests/
            test_member1.py
            test_training.py
            test_member3.py
        requirements-member1.txt
        README.md
        .gitignore

Dataset and checkpoint directories are local resources and
are excluded from Git.

## 5. Dataset Setup

Use the authorised FER2013 dataset provided through the university DLE.

Extract the original dataset partitions into:

- data/train/
- data/test/

Each partition must contain the seven expression class directories.

| Partition | Images |
|---|---:|
| Development training | 22967 |
| Validation | 5742 |
| Reserved testing | 7178 |
| Total | 35887 |

Training and validation were generated from the original 28709
training images using stratified splitting.

- Validation ratio: 20%.
- Random seed: 42.
- Original testing partition preserved.
- Training and validation manifest fingerprints verified.

### Class Mapping

| Label | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

## 6. Environment Setup

Verified development environments include Windows, Python 3.14,
PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130 and CUDA 13.0.

Experiments were conducted using NVIDIA RTX 2050 and RTX 3050 GPUs.

Create a Python virtual environment:

    python -m venv .venv

Activate the environment in PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the verified CUDA-enabled PyTorch versions:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

Install project dependencies:

    python -m pip install -r requirements-member1.txt --extra-index-url https://download.pytorch.org/whl/cu130

Other platforms may require compatible Python and PyTorch builds.

## 7. Data Pipeline

Dataset analysis:

    python -m src.data.data_analysis

Generate the stratified dataset partitions:

    python -m src.data.dataset

Existing verified manifests should be reused.

### DataLoader Interface

    from src.data.dataloaders import get_dataloaders

    train_loader, validation_loader = get_dataloaders()

### Preprocessing Configuration

| Property | Value |
|---|---|
| Image dimensions | 48 x 48 |
| Input channels | 1 |
| Colour mode | Grayscale |
| Normalisation mean | 0.5 |
| Normalisation standard deviation | 0.5 |

## 8. Baseline CNN Architecture

The baseline architecture contains:

- Two convolutional layers.
- ReLU activation functions.
- Two max-pooling layers.
- A fully connected hidden layer with 128 units.
- Seven output logits.
- 1199495 trainable parameters.

Model construction:

    from src.models.baseline_cnn import build_baseline_model

    model = build_baseline_model()

## 9. Experimental Methodology

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs per model | 20 |
| Random seed | 42 |
| Weight decay | 0.0 |
| Selection metric | Validation macro F1 |

Four independent improvement strategies were evaluated:

1. Dropout regularisation.
2. Batch normalisation.
3. Training-only data augmentation.
4. Class-weighted cross-entropy loss.

All five models completed 20 epochs each.

The experiments used the same development partitions and
validation protocol.

## 10. Consolidated Validation Results

| Model | Accuracy | Macro F1 | Loss | Selected epoch |
|---|---:|---:|---:|---:|
| Baseline | 52.14% | 50.24% | 2.289449 | 11 |
| Dropout | 54.02% | 50.12% | 1.372409 | 13 |
| BatchNorm | 52.35% | 49.60% | 1.476659 | 12 |
| Augmentation | 54.89% | 49.27% | 1.182610 | 20 |
| Class-weighted | 50.26% | 47.51% | 1.526176 | 9 |

The baseline achieved the highest observed validation macro F1.

Augmentation achieved the highest validation accuracy and
lowest selected-checkpoint validation loss.

None of the improvement strategies exceeded the baseline
under the predefined macro F1 selection criterion.

Statistical significance was not established.

[Full model comparison](results/comparison/final/model_comparison.csv)

[Per-class comparison](results/comparison/final/per_class_comparison.csv)

![Validation macro F1](results/comparison/final/validation_macro_f1_comparison.png)

![Validation accuracy](results/comparison/final/validation_accuracy_comparison.png)

## 11. Final Model Selection

The original baseline CNN from epoch 11 was selected using
full-precision validation macro F1.

| Property | Value |
|---|---|
| Selected model | Baseline CNN |
| Selected epoch | 11 |
| Validation macro F1 | 0.5023978219562621 |
| Trainable parameters | 1199495 |

Selection was frozen before held-out test inference.

[Final model selection record](results/selection/final_model.json)

### Required Checkpoint

    checkpoints/baseline/best_model.pth

Expected SHA-256:

    10e8fa2b089adb412cea1a2709a708a73be89608eef19cc081ccf695bb98832e

The original checkpoint must be transferred separately
to authorised group members.

Do not retrain or substitute another checkpoint for
the frozen selected model.

## 12. Final Held-Out Test Results

The selected baseline model was evaluated on all 7178
reserved test images without training or parameter updates.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Accuracy | 52.14% | 51.07% |
| Macro precision | 51.42% | 51.52% |
| Macro recall | 49.41% | 49.13% |
| Macro F1 | 50.24% | 50.12% |
| Weighted F1 | 52.57% | 51.49% |
| Loss | 2.289449 | 2.317898 |

Correct predictions: 3666.

Incorrect predictions: 3512.

The model selection and original model parameters remained unchanged.

[Final evaluation summary](results/test/evaluation_summary.json)

[Classification report](results/test/classification_report.csv)

![Held-out test confusion matrix](results/test/confusion_matrix.png)

## 13. Execution Commands

These commands document the completed experimental procedures.

### Baseline

    python -m src.training.train
    python -m src.training.evaluate

### Dropout

    python -m src.training.run_experiment --experiment dropout --stage train
    python -m src.training.run_experiment --experiment dropout --stage evaluate

### Batch Normalisation

    python -m src.training.run_experiment --experiment batchnorm --stage train
    python -m src.training.run_experiment --experiment batchnorm --stage evaluate

### Data Augmentation

    python -m src.training.run_experiment --experiment augmentation --stage train
    python -m src.training.run_experiment --experiment augmentation --stage evaluate

### Class-Weighted Loss

    python -m src.training.run_experiment --experiment class_weighted --stage train
    python -m src.training.run_experiment --experiment class_weighted --stage evaluate

### Consolidated Comparison

    python -m src.training.compare_models

### Final Model Selection

    python -m src.training.select_best_model

### Held-Out Evaluation

    python -m src.training.evaluate_test

Completed experiments must not be rerun over existing outputs.

The held-out dataset must not be used for model tuning.

## 14. Automated Testing

Latest combined regression results:

| Test suite | Passed | Failed | Deferred |
|---|---:|---:|---:|
| Member 1 | 6 | 0 | 0 |
| Member 2 | 10 | 0 | 1 |
| Member 3 | 9 | 0 | 0 |
| Total | 25 | 0 | 1 |

Execution duration: 25.612 seconds.

One checkpoint integrity test was deferred because dropout
and batch normalisation checkpoints were unavailable locally.

Run Member 3 tests:

    python -m unittest discover -s tests -p "test_member3.py" -v

Run the complete group suite after restoring all checkpoints:

    python -m unittest discover -s tests -p "test_*.py" -v

The full suite requires the dataset, generated manifests,
experimental results and original model checkpoints.

## 15. Real-Time Webcam Integration

Member 4 will implement:

- Webcam video capture.
- Face detection.
- Face-region preprocessing.
- Selected CNN checkpoint loading.
- Real-time expression classification.
- Display of model scores.
- Functional webcam testing.

The original baseline checkpoint, class mapping and
preprocessing configuration must be preserved.

Webcam implementation and real-world verification
have not yet been completed.

Real-person demonstrations must be conducted with consent.

## 16. Known Limitations

- Experiments used a single random seed.
- Statistical significance was not established.
- Image-content duplication has not been audited.
- Subject-level independence has not been established.
- Dataset labels have not been independently validated.
- Different GPU models were used across experiments.
- The final model achieved 51.07% held-out accuracy.
- Softmax scores have not been validated as calibrated confidence.
- Real-world webcam performance remains unverified.

Facial expression predictions must not be interpreted as
definitive assessments of a person's emotional state.

## 17. Academic Integrity

This repository provides technical development documentation
and is not a substitute for the final coursework report.
