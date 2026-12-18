# Facial Expression Recognition Using Deep Learning

<!-- MEMBER4_APPLICATION_START -->

## Real-Time Facial Expression Recognition Application

The project includes a working desktop application
that integrates the selected FER2013 convolutional
neural network with live webcam capture and OpenCV
face detection.

The application was implemented and evaluated by
Member 4 using a CPU-based execution environment.

### Application Features

- Live webcam capture.
- OpenCV Haar face detection with eye verification and duplicate filtering.
- Multiple-face classification.
- Seven facial expression categories.
- A bounding box, predicted expression and percentage score for each face.
- Score smoothing across frames for the largest face.
- During continuous tracking, the label and score for that face refresh every 0.5 seconds.
- CPU-compatible model inference.
- Automatic camera resource cleanup.
- Local processing without image or video recording.

### Supported Expression Categories

| Index | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

### Application Architecture

```mermaid
flowchart TD
    A[Live webcam] --> B[Grayscale conversion]
    B --> C[Face detection]
    C --> D{Faces detected?}
    D -->|Yes| E[Face cropping]
    E --> F[48 x 48 preprocessing]
    F --> G[Trained baseline CNN]
    G --> H[Seven expression scores]
    H --> L[Smooth scores for the largest face]
    L --> I[Show labels and scores on the webcam feed]
    D -->|No| I
    I --> J{Exit requested?}
    J -->|No| A
    J -->|Yes| K[Release camera]
```

## Quick Start - CPU Application

### Pre-trained Model Availability

The final selected Baseline CNN model is included directly
in this GitHub repository.

| Model information | Details |
|---|---|
| Architecture | Baseline CNN |
| Selected epoch | 11 |
| Model size | 13.74 MiB |
| Total parameters | 1,199,495 |
| Input resolution | 48 x 48 grayscale |
| Output classes | 7 |
| Application execution | CPU |

**Model location**

[checkpoints/baseline/best_model.pth](checkpoints/baseline/best_model.pth)

The trained model is included when cloning this repository
or downloading the complete project ZIP from GitHub.

To run the real-time application:

- No separate trained model download is required.
- No separate model ZIP extraction is required.
- No original FER2013 dataset download is required.
- No model retraining is required.
- No dedicated NVIDIA GPU is required.

The application verifies the checkpoint using SHA-256
before loading the trained weights.

Follow the installation instructions below to install
the required dependencies and launch the application.

The original FER2013 dataset and additional experimental
checkpoints are only required for the relevant research,
training and group regression workflows.

The following instructions describe the tested
Windows 11 and Python 3.14 x64 environment.

The application does not require the original FER2013
dataset, additional training or an NVIDIA GPU.

### 1. Clone the repository

```powershell
git clone https://github.com/udeshrashmika/PUSL3123_W2.git
Set-Location PUSL3123_W2
```

### 2. Create a Python virtual environment

```powershell
python -m venv .venv
```

### 3. Install CPU PyTorch

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install application dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-member4.txt
.\.venv\Scripts\python.exe -m pip check
```

### 5. Verify the trained checkpoint

The application requires the following trained model.

```text
checkpoints/baseline/best_model.pth
```

Verify checkpoint integrity before running the application.

```powershell
.\.venv\Scripts\python.exe -c "from src.application.model_loader import verify_checkpoint; verify_checkpoint(); print('Checkpoint verified')"
```

The selected checkpoint has the following SHA-256 fingerprint.

```text
10e8fa2b089adb412cea1a2709a708a73be89608eef19cc081ccf695bb98832e
```

### 6. Start the application

```powershell
.\.venv\Scripts\python.exe -m src.application.main
```

Allow camera access if requested by the operating system.

| Control | Action |
|---|---|
| Q | Exit application |
| ESC | Exit application |
| Close window | Request application exit |

The default camera index is zero.

Camera and application settings can be adjusted in
[config.py](src/application/config.py).

## Application Implementation

```text
src/application/
|-- __init__.py
|-- config.py
|-- model_loader.py
|-- webcam.py
|-- face_detector.py
|-- emotion_predictor.py
|-- display.py
|-- main.py
|-- benchmark.py
```

| Module | Responsibility |
|---|---|
| [Configuration](src/application/config.py) | Shared application settings |
| [Model loader](src/application/model_loader.py) | Checkpoint validation and loading |
| [Webcam](src/application/webcam.py) | Camera capture and cleanup |
| [Face detector](src/application/face_detector.py) | Face detection and cropping |
| [Expression predictor](src/application/emotion_predictor.py) | CNN classification |
| [Display](src/application/display.py) | Graphical interface |
| [Main](src/application/main.py) | Application integration |
| [Benchmark](src/application/benchmark.py) | Performance measurement |

## Application Performance

The following measurements were collected during a
dedicated application benchmark.

### Hardware and configuration

| Component | Configuration |
|---|---|
| Processor | Intel Core i5-1335U |
| RAM | Approximately 8 GB |
| Execution device | CPU |
| Camera resolution | 640 x 480 |
| Python | 3.14.11 |
| PyTorch | 2.14.1+cpu |
| Torchvision | 0.29.1+cpu |
| OpenCV package | 4.13.0.92 |
| Warm-up | 5 seconds |

### Measured results

| Metric | Result |
|---|---:|
| Benchmark duration | 60.0458 seconds |
| Total frames processed | 793 |
| Frames with detections | 775 |
| Total predictions | 780 |
| Average application FPS | 13.2066 |
| Average frame processing time | 75.6975 ms |
| Average face detection time | 37.2938 ms |
| Average prediction batch time | 9.857 ms |
| Median prediction batch time | 7.5235 ms |
| 95th percentile prediction batch time | 22.843 ms |
| Average rendering time | 20.6644 ms |
| Frames containing detections | 97.7301% |

Prediction batch timing includes cropping, preprocessing
and classification on frames containing detected faces.

The percentage of frames containing detections describes
detection frequency. It does not measure recognition
accuracy.

### Performance Visualisations

#### Application frame rate

![Application FPS](results/application/fps_over_time.png)

#### Prediction latency

![Prediction latency](results/application/inference_latency.png)

#### Processing time comparison

![Processing time](results/application/processing_time_comparison.png)

### Supporting Benchmark Evidence

- [Benchmark summary](results/application/benchmark_summary.json)
- [Frame-level measurements](results/application/performance_metrics.csv)

The benchmark protects previously recorded outputs
against accidental replacement.

## Application Testing

Member 4 implemented 20 automated regression tests.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_member4.py" -v
```

| Measurement | Recorded result |
|---|---:|
| Tests executed | 20 |
| Tests passed | 20 |
| Failures | 0 |
| Errors | 0 |

The application tests cover configuration, trained model
integrity, inference, preprocessing, camera management,
face detection, graphical rendering and benchmark
consistency.

[Test implementation](tests/test_member4.py)

## Selected Model and Application Limitations

The application uses the original baseline CNN selected
through validation Macro F1.

| Metric | Recorded result |
|---|---:|
| Selected epoch | 11 |
| Model parameters | 1,199,495 |
| Validation Macro F1 | 50.24% |
| Held-out test accuracy | 51.07% |
| Held-out test Macro F1 | 50.12% |
| Held-out test samples | 7,178 |

The held-out classification results were produced by
Member 3 before application integration.

Live webcam classification accuracy was not independently
measured against annotated ground truth.

The application may produce incorrect classifications
under different lighting conditions, face orientations,
occlusions and camera resolutions.

The displayed softmax scores are uncalibrated model
outputs.

## Privacy and Responsible Use

Webcam frames are processed locally.

The application does not intentionally record images,
save video or transmit camera frames to an external
service.

Users should obtain consent from participants before
demonstrating the application.

The system classifies visible facial expression patterns.
Its predictions do not establish a person's internal
emotional state or psychological condition.

## Member 4 Technical Handover

- [Member 4 technical documentation](docs/member4.md)
- [CPU application requirements](requirements-member4.txt)
- [Application source code](src/application/)
- [Application benchmark results](results/application/)
- [Application regression tests](tests/test_member4.py)

---

<!-- MEMBER4_APPLICATION_END -->


**Module:** PUSL3123 - Artificial Intelligence and Machine Learning

**Assessment:** W2

**Dataset:** FER2013

**Framework:** PyTorch

## 1. Project Overview

This project investigates facial expression classification using
convolutional neural networks and the FER2013 dataset.

The project includes dataset preparation, baseline CNN development,
controlled ablation experiments, final model selection, held-out
evaluation and completed real-time webcam integration.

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
| Automated regression testing | 25 earlier tests passed, 1 deferred, plus 20 Member 4 tests passed separately |
| Real-time webcam integration | Completed |
| Final coursework report and video | Pending |

## 3. Group Responsibilities

| Member | Responsibilities | Development status |
|---|---|---|
| Member 1 | Dataset analysis, preprocessing, DataLoaders and baseline architecture | Completed |
| Member 2 | Training engine, baseline training, dropout and batch normalisation | Completed |
| Member 3 | Augmentation, class weighting, model comparison, selection and test evaluation | Completed |
| Member 4 | Real-time face detection, webcam classification, graphical interface and benchmarking | Completed |

### Individual Documentation

- [Member 1 documentation](docs/member1.md)
- [Member 2 documentation](docs/member2.md)
- [Member 3 documentation](docs/member3.md)
- [Member 4 documentation](docs/member4.md)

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

The original dataset and experimental checkpoints are excluded
from Git by default. The selected baseline checkpoint is the
deployment exception and is required by the webcam application.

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

The application expects the selected checkpoint at the path above.
Verify its SHA-256 fingerprint before execution. If the checkpoint
is missing from a working copy, restore the original verified model.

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

### Member 4 Application Regression Tests

The application regression suite was executed separately
on the CPU deployment environment.

| Measurement | Result |
|---|---:|
| Tests executed | 20 |
| Passed | 20 |
| Failures | 0 |
| Errors | 0 |
| Recorded execution time | 1.000 seconds |

Run the application regression tests:

    python -m unittest discover -s tests -p "test_member4.py" -v

The application suite requires the selected baseline checkpoint
and the recorded application benchmark files.

The earlier regression results above are preserved as a
separate development record.

## 15. Real-Time Webcam Integration

Member 4 implemented the following application components:

- Webcam video capture.
- Face detection.
- Face-region preprocessing.
- Selected CNN checkpoint loading.
- Real-time expression classification.
- Display of the top expression and its score for each detected face.
- Functional webcam testing.

The application preserves the original baseline checkpoint,
class mapping and preprocessing configuration.

Webcam integration and functional testing were completed.
The dedicated CPU benchmark processed 793 frames and generated
780 facial expression predictions over approximately 60 seconds.
The observed average application throughput was 13.21 FPS.

The webcam session did not establish classification accuracy.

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
- Webcam throughput was measured on one CPU-based laptop.
- Webcam classification accuracy remains independently unverified.
- Performance may vary across hardware and lighting conditions.

Facial expression predictions must not be interpreted as
definitive assessments of a person's emotional state.

## 17. Academic Integrity

This repository provides technical development documentation
and is not a substitute for the final coursework report.
