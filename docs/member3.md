# Member 3 - Advanced Ablation Experiments and Final Model Evaluation

**Module:** PUSL3123 - Artificial Intelligence and Machine Learning

**Project:** Facial Expression Recognition Using Deep Learning

**Dataset:** FER2013

**Framework:** PyTorch

## 1. Individual Responsibilities

Member 3 extended the existing CNN training pipeline with two independent ablation strategies, consolidated all five experimental results, selected the final model and conducted the held-out evaluation.

Completed contributions:

- Training-only data augmentation.
- Class-weighted cross-entropy loss.
- Experiment runner integration.
- Training and evaluation of two CNN configurations.
- Automated five-model comparison.
- Validation-based final model selection.
- Original baseline checkpoint restoration.
- Deterministic test dataset loading.
- Final held-out model evaluation.
- Automated regression testing.
- Preparation for webcam integration.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows 11 Pro |
| Processor | Intel Core i5-11400H |
| RAM | 15.71 GiB |
| Python | 3.14.11 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 4 GiB |
| CUDA runtime | 13.0 |

CUDA computation, forward and backward passes, optimizer updates and checkpoint restoration were verified.

## 3. Dataset Configuration

| Partition | Images |
|---|---:|
| Original training dataset | 28709 |
| Development training subset | 22967 |
| Validation subset | 5742 |
| Reserved test dataset | 7178 |
| Total | 35887 |

The original stratified 80:20 development split and random seed 42 were preserved.

Training and validation manifest fingerprints matched the previous experiments.

The reserved test dataset was not used for training or model selection.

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

## 4. Shared Experimental Configuration

| Hyperparameter | Value |
|---|---|
| Architecture | Baseline CNN |
| Input dimensions | 1 x 48 x 48 |
| Output classes | 7 |
| Trainable parameters | 1199495 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs per experiment | 20 |
| Random seed | 42 |
| Weight decay | 0.0 |
| Workers | 0 |
| Normalisation mean | 0.5 |
| Normalisation standard deviation | 0.5 |
| Selection metric | Validation macro F1 |

The two additional strategies were evaluated independently. Validation preprocessing and unweighted validation loss remained unchanged.

## 5. Improvement Strategy 3 - Data Augmentation

| Transformation | Configuration |
|---|---|
| Horizontal flip | Probability 0.5 |
| Rotation | Maximum 10 degrees |
| Translation | Up to 10% |
| Scaling | 0.95 to 1.05 |
| Brightness | 0.10 |
| Contrast | 0.10 |
| Interpolation | Bilinear |
| Affine fill | 127 |

Augmentation was applied exclusively during training.

### Results

All 20 epochs were completed. Epoch 20 was selected.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 55.13% | 54.89% |
| Macro precision | 51.64% | 51.53% |
| Macro recall | 47.40% | 48.59% |
| Macro F1 | 47.89% | 49.27% |
| Weighted F1 | 54.13% | 53.65% |
| Loss | 1.181138 | 1.182610 |

Compared with baseline:

- Accuracy increased by 2.75 percentage points.
- Validation loss decreased by approximately 1.106839.
- Macro F1 decreased by 0.97 percentage points.

Augmentation achieved the highest validation accuracy and lowest validation loss among the five models.

The results indicate reduced signs of overfitting. However, augmented training accuracy is not directly comparable with clean training accuracy.

The primary selection metric did not improve.

## 6. Improvement Strategy 4 - Class-Weighted Loss

Balanced inverse-frequency weights were calculated exclusively from the training subset.

Formula:

    w_c = N / (K * n_c)

N represents the total training images, K represents the number of classes and n_c represents the number of training images belonging to class c.

| Expression | Training images | Weight |
|---|---:|---:|
| Angry | 3196 | 1.026596 |
| Disgust | 349 | 9.401146 |
| Fear | 3277 | 1.001221 |
| Happy | 5772 | 0.568434 |
| Neutral | 3972 | 0.826032 |
| Sad | 3864 | 0.849120 |
| Surprise | 2537 | 1.293260 |

Weighted cross-entropy was used only during training.

No augmentation was applied to this experiment.

### Results

All 20 epochs were completed. Epoch 9 was selected.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 70.72% | 50.26% |
| Macro precision | 70.66% | 46.96% |
| Macro recall | 74.54% | 48.60% |
| Macro F1 | 72.30% | 47.51% |
| Weighted F1 | 70.71% | 50.05% |
| Loss | 0.697334 | 1.526176 |

Weighted training loss and unweighted validation loss are not directly comparable.

### Minority-Class Analysis

| Disgust metric | Baseline | Class-weighted |
|---|---:|---:|
| Precision | 48.61% | 35.34% |
| Recall | 40.23% | 47.13% |
| F1 | 44.03% | 40.39% |

Disgust recall increased by approximately 6.90 percentage points, but precision and F1 decreased.

Overall validation macro F1 decreased by 2.73 percentage points.

Final training accuracy reached 96.34%, while validation accuracy remained at 47.61%, indicating substantial overfitting.

## 7. Consolidated Five-Model Comparison

All five models completed 20 epochs each, resulting in 100 completed training epochs.

| Model | Accuracy | Macro F1 | Validation loss | Best epoch |
|---|---:|---:|---:|---:|
| Baseline | 52.14% | 50.24% | 2.289449 | 11 |
| Dropout | 54.02% | 50.12% | 1.372409 | 13 |
| BatchNorm | 52.35% | 49.60% | 1.476659 | 12 |
| Augmentation | 54.89% | 49.27% | 1.182610 | 20 |
| Class-weighted | 50.26% | 47.51% | 1.526176 | 9 |

The comparison audited training configurations, manifest fingerprints, epoch histories, confusion matrices, classification metrics and locally available checkpoint fingerprints.

Baseline achieved the highest observed validation macro F1.

Augmentation achieved the highest validation accuracy.

None of the four strategies improved the predefined primary selection metric.

Statistical superiority was not established.

## 8. Final Model Selection

| Property | Value |
|---|---|
| Selected model | Baseline CNN |
| Selected epoch | 11 |
| Validation macro F1 | 0.5023978219562621 |
| Input dimensions | 1 x 48 x 48 |
| Output classes | 7 |
| Trainable parameters | 1199495 |

Full-precision validation macro F1 determined the ranking.

Exact ties would retain the earlier model in the declared experiment order.

The selection was frozen before test inference.

Selection record:

    results/selection/final_model.json

Original checkpoint:

    checkpoints/baseline/best_model.pth

SHA-256:

    10e8fa2b089adb412cea1a2709a708a73be89608eef19cc081ccf695bb98832e

The original checkpoint was restored without retraining.

Strict state dictionary loading and CPU and CUDA inference were verified.

## 9. Final Held-Out Test Evaluation

The frozen baseline model was evaluated on all 7178 reserved test images.

A single evaluation fulfilled both baseline and final-model roles because the same model was selected.

Evaluation used deterministic preprocessing, sequential loading, batch size 64, unweighted cross-entropy, evaluation mode and disabled gradient computation.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Accuracy | 52.14% | 51.07% |
| Macro precision | 51.42% | 51.52% |
| Macro recall | 49.41% | 49.13% |
| Macro F1 | 50.24% | 50.12% |
| Weighted F1 | 52.57% | 51.49% |
| Loss | 2.289449 | 2.317898 |

| Prediction outcome | Count |
|---|---:|
| Correct | 3666 |
| Incorrect | 3512 |
| Total | 7178 |

### Per-Class Test Performance

| Expression | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Angry | 37.01% | 44.47% | 40.40% | 958 |
| Disgust | 56.82% | 45.05% | 50.25% | 111 |
| Fear | 37.49% | 35.25% | 36.34% | 1024 |
| Happy | 73.84% | 69.67% | 71.69% | 1774 |
| Neutral | 45.05% | 45.42% | 45.23% | 1233 |
| Sad | 37.94% | 40.50% | 39.18% | 1247 |
| Surprise | 72.53% | 63.54% | 67.74% | 831 |

Happy achieved the highest test F1, while fear achieved the lowest.

Validation and test macro F1 differed by approximately 0.12 percentage points.

These similar aggregate scores do not establish real-world robustness.

The original checkpoint, model parameters and frozen selection record remained unchanged.

## 10. Software Architecture

| File | Responsibility |
|---|---|
| src/data/augmentation.py | Training-only augmentation |
| src/data/test_dataset.py | Deterministic test dataset |
| src/training/class_weights.py | Weighted training criterion |
| src/training/run_experiment.py | Extended experiment runner |
| src/training/compare_models.py | Five-model comparison |
| src/training/select_best_model.py | Frozen final selection |
| src/training/evaluate_test.py | Held-out evaluation |
| tests/test_member3.py | Automated regression tests |
| docs/member3.md | Individual documentation |

The existing baseline architecture, shared configuration, training engine and validation preprocessing were preserved.

## 11. Execution Commands

Run from the project root using the configured virtual environment.

### Augmentation

    python -m src.training.run_experiment --experiment augmentation --stage train
    python -m src.training.run_experiment --experiment augmentation --stage evaluate

### Class-Weighted Loss

    python -m src.training.run_experiment --experiment class_weighted --stage train
    python -m src.training.run_experiment --experiment class_weighted --stage evaluate

### Comparison

    python -m src.training.compare_models

### Final Selection

    python -m src.training.select_best_model

### Held-Out Evaluation

    python -m src.training.evaluate_test

These commands document the original execution procedure.

Completed experiments must not be rerun over existing results. Test results must not be used for model tuning.

### Member 3 Tests

    python -m unittest discover -s tests -p "test_member3.py" -v

### Complete Group Tests

    python -m unittest discover -s tests -p "test_*.py" -v

The complete group test suite requires all original checkpoints.

## 12. Experimental Output Files

| Directory | Contents |
|---|---|
| results/ablation/augmentation/ | Augmentation results |
| results/ablation/class_weighted/ | Weighted loss results |
| results/comparison/final/ | Five-model comparison |
| results/selection/ | Frozen selection |
| results/test/ | Held-out evaluation |

Final evaluation outputs:

- evaluation_summary.json
- confusion_matrix.csv
- confusion_matrix.png
- classification_report.csv
- classification_report.txt
- validation_vs_test.csv
- per_class_f1.png

Dataset images and model checkpoints are excluded from Git.

Checkpoints must be transferred separately to authorised group members and verified using SHA-256.

## 13. Testing and Verification

| Test suite | Passed | Failed | Deferred |
|---|---:|---:|---:|
| Member 1 | 6 | 0 | 0 |
| Member 2 | 10 | 0 | 1 |
| Member 3 | 9 | 0 | 0 |
| Total | 25 | 0 | 1 |

Execution duration: 25.612 seconds.

The original checkpoint integrity test was deferred because dropout and batch normalisation checkpoints were unavailable locally.

Baseline, augmentation and class-weighted checkpoints were available and verified.

Held-out inference was not repeated during regression testing.

## 14. Limitations

- Experiments used one random seed and one validation partition.
- Statistical significance was not established.
- Different GPU models were used across group members.
- File-path separation does not establish image-content uniqueness or subject-level independence.
- Inventory fingerprints represent paths and labels rather than image contents.
- Augmentation and class-weight configurations were not exhaustively optimised.
- Weighted training loss and unweighted validation loss are not directly comparable.
- The final model incorrectly classified 3512 test images.
- Softmax scores have not been validated as calibrated confidence.
- Real-world webcam performance remains unverified.
- Facial expression labels do not reliably establish internal emotional states.

## 15. Handover to Member 4

The selected model is the original baseline CNN from epoch 11.

Member 4 should preserve:

- Original checkpoint fingerprint.
- Baseline CNN architecture.
- Grayscale input.
- Image dimensions of 48 x 48.
- Normalisation mean and standard deviation of 0.5.
- Original seven-class mapping.
- Evaluation mode during inference.

The webcam application should perform face detection, face-region preprocessing and facial expression classification.

Real-person demonstrations must be conducted with consent.

Softmax scores must not be interpreted as validated probabilities of internal emotional states.

The frozen model selection must remain unchanged.

## 16. AI Assistance Disclosure

AI assistance was used for development planning, code generation, debugging, automated test preparation and documentation support.

The final coursework declaration must accurately disclose these uses and comply with the module's authorised AI usage requirements.

## 17. Completion Status

- Data augmentation: completed.
- Class-weighted loss: completed.
- Both ablation training experiments: completed.
- Five-model comparison: completed.
- Final model selection: completed.
- Original baseline restoration: completed.
- Held-out evaluation: completed.
- Member 3 automated tests: completed.
- Combined runnable regression tests: 25 passed.
- Original checkpoint integrity test: deferred.
- GitHub publication: pending.
- Member 4 handover: pending.
