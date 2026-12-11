# Member 2 – Model Training, Evaluation and Ablation Experiments

**Module:** PUSL3123 – Artificial Intelligence and Machine Learning  
**Project:** Facial Expression Recognition Using Deep Learning  
**Dataset:** FER2013  
**Framework:** PyTorch

## 1. Individual Responsibilities

Member 2 was responsible for developing the reusable model training and evaluation pipeline, training the baseline CNN, conducting controlled ablation experiments, and generating comparative performance results.

The completed contributions include:

- Shared experimental configuration.
- Reusable training and validation engine.
- Model checkpoint management.
- Baseline CNN training and evaluation.
- Dropout regularisation experiment.
- Batch normalisation experiment.
- Classification metrics and visualisation.
- Consolidated experimental analysis.
- Automated integration and regression testing.
- Preparation of reusable components for Member 3.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.14.0 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| GPU | NVIDIA GeForce RTX 2050 |
| GPU memory | 4 GiB |
| CUDA runtime | 13.0 |
| NumPy | 2.5.4 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.10.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Pillow | 13.0.0 |

CUDA availability and actual GPU matrix computation were successfully verified before model training.

## 3. Dataset Configuration

The existing data pipeline developed by Member 1 was reused without architectural modification.

| Dataset partition | Number of images |
|---|---:|
| Original training dataset | 28,709 |
| Development training subset | 22,967 |
| Validation subset | 5,742 |
| Reserved testing dataset | 7,178 |
| Total dataset | 35,887 |

A stratified 80:20 development split was generated using random seed 42.

The training and validation manifests were verified, and SHA-256 manifest fingerprints were recorded to ensure consistent partition definitions across experiments.

The reserved testing dataset was not used for model training, checkpoint selection or experimental evaluation.

### Class Mapping

| Label | Facial expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

## 4. Shared Training Configuration

All three experiments used the following common settings.

| Hyperparameter | Value |
|---|---|
| Input dimensions | 1 × 48 × 48 |
| Number of output classes | 7 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Training epochs | 20 |
| Random seed | 42 |
| Weight decay | 0.0 |
| Number of workers | 0 |
| Normalisation mean | 0.5 |
| Normalisation standard deviation | 0.5 |
| Model selection criterion | Highest validation macro F1-score |

Macro F1-score was selected as the primary model-selection metric because FER2013 contains imbalanced class distributions.

Each model was trained independently from fresh initial parameters. Shared convolutional and linear layer initialization consistency was verified through automated tests.

## 5. Baseline CNN

The baseline architecture developed by Member 1 was reused as the reference model.

The model consists of:

- Two convolutional layers.
- ReLU activation functions.
- Two max-pooling layers.
- A flattening operation.
- A fully connected hidden layer with 128 units.
- A seven-class output layer.

The baseline contains 1,199,495 trainable parameters.

No dropout, batch normalisation, data augmentation or class weighting was applied.

### Baseline Results

The model completed all 20 training epochs. Epoch 11 was selected according to the highest validation macro F1-score.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 93.63% | 52.14% |
| Macro precision | 93.90% | 51.42% |
| Macro recall | 93.58% | 49.41% |
| Macro F1-score | 93.73% | 50.24% |
| Weighted F1-score | 93.63% | 52.57% |
| Cross-entropy loss | 0.206719 | 2.289449 |

The baseline exhibited substantial overfitting. By epoch 20, training accuracy reached 98.49%, whereas validation accuracy remained at 51.72%. Validation loss increased from its minimum of 1.2865 at epoch 4 to 3.8547 at epoch 20.

## 6. Improvement Strategy 1 – Dropout Regularisation

The dropout experiment introduced a dropout layer with probability p = 0.5 after the fully connected hidden ReLU activation.

The remaining baseline architecture and training configuration were preserved.

Dropout was enabled during training and disabled during validation and inference.

The model retained 1,199,495 trainable parameters.

### Dropout Results

All 20 epochs were completed, with epoch 13 selected as the best checkpoint.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 68.97% | 54.02% |
| Macro precision | 67.87% | 55.76% |
| Macro recall | 64.59% | 48.50% |
| Macro F1-score | 65.83% | 50.12% |
| Weighted F1-score | 68.76% | 53.44% |
| Cross-entropy loss | 0.801543 | 1.372409 |

Compared with the baseline, dropout increased validation accuracy by 1.88 percentage points and reduced validation loss by 0.917039.

However, validation macro F1-score decreased by approximately 0.12 percentage points.

The lower validation loss and smaller observed training–validation accuracy gap indicate reduced signs of overfitting. Nevertheless, training-mode dropout affects direct comparison of training accuracy.

The experiment therefore demonstrated mixed improvements rather than a consistent improvement across all classification metrics.

## 7. Improvement Strategy 2 – Batch Normalisation

The batch normalisation experiment introduced two BatchNorm2d layers after the convolutional layers and before their corresponding ReLU activations.

The configuration was:

- First BatchNorm layer: 32 channels.
- Second BatchNorm layer: 64 channels.
- Epsilon: 0.00001.
- Momentum: 0.1.
- Affine parameters enabled.
- Running statistics enabled.

Dropout was not applied to this model.

The model contained 1,199,687 trainable parameters, representing an increase of 192 parameters over the baseline.

### Batch Normalisation Results

All 20 training epochs were completed, with epoch 12 selected as the best checkpoint.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 75.53% | 52.35% |
| Macro precision | 76.44% | 53.68% |
| Macro recall | 74.03% | 48.13% |
| Macro F1-score | 75.08% | 49.60% |
| Weighted F1-score | 75.44% | 52.43% |
| Cross-entropy loss | 0.669778 | 1.476659 |

Compared with the baseline, batch normalisation increased validation accuracy by approximately 0.21 percentage points and reduced validation loss by 0.812790.

However, validation macro F1-score decreased by approximately 0.64 percentage points.

The experiment did not demonstrate an improvement in the primary model-selection metric under the selected configuration.

## 8. Comparative Experimental Results

All metrics below were reproduced by reloading the selected checkpoints and evaluating the same validation partition.

| Metric | Baseline | Dropout | BatchNorm |
|---|---:|---:|---:|
| Validation accuracy | 52.14% | 54.02% | 52.35% |
| Macro precision | 51.42% | 55.76% | 53.68% |
| Macro recall | 49.41% | 48.50% | 48.13% |
| Macro F1-score | 50.24% | 50.12% | 49.60% |
| Weighted F1-score | 52.57% | 53.44% | 52.43% |
| Validation loss | 2.289449 | 1.372409 | 1.476659 |
| Selected epoch | 11 | 13 | 12 |
| Trainable parameters | 1,199,495 | 1,199,495 | 1,199,687 |
| Peak allocated GPU memory | 93.93 MiB | 93.93 MiB | 120.56 MiB |

### Per-Class F1-score

| Expression | Baseline | Dropout | BatchNorm |
|---|---:|---:|---:|
| Angry | 41.32% | 41.94% | 38.26% |
| Disgust | 44.03% | 38.98% | 41.22% |
| Fear | 40.50% | 36.34% | 37.31% |
| Happy | 72.29% | 73.72% | 72.95% |
| Neutral | 46.59% | 50.41% | 47.55% |
| Sad | 40.45% | 43.15% | 42.62% |
| Surprise | 66.50% | 66.30% | 67.30% |

### Observed Training–Validation Accuracy Gaps

| Model | Final training accuracy | Final validation accuracy | Observed gap |
|---|---:|---:|---:|
| Baseline | 98.49% | 51.72% | 46.77 pp |
| Dropout | 77.39% | 53.31% | 24.08 pp |
| BatchNorm | 90.66% | 50.52% | 40.14 pp |

The dropout model achieved the highest validation accuracy and lowest selected-checkpoint validation loss.

The baseline achieved the highest observed validation macro F1-score among the three evaluated configurations. However, the differences were small and statistical significance was not established.

## 9. Software Architecture

| File | Responsibility |
|---|---|
| `src/training/config.py` | Shared experimental configuration |
| `src/training/engine.py` | Training, validation and performance metrics |
| `src/training/train.py` | Training controller and checkpoint management |
| `src/training/evaluate.py` | Evaluation reports and visualisation |
| `src/training/run_experiment.py` | Reusable ablation experiment runner |
| `src/models/dropout_cnn.py` | Dropout CNN architecture |
| `src/models/batchnorm_cnn.py` | Batch normalisation CNN architecture |
| `tests/test_training.py` | Member 2 automated regression tests |

## 10. Execution Commands

Run these commands from the project root using the configured Python virtual environment.

### Baseline Training

```powershell
python -m src.training.train
```

### Baseline Evaluation

```powershell
python -m src.training.evaluate
```

### Dropout Experiment

```powershell
python -m src.training.run_experiment --experiment dropout --stage train
python -m src.training.run_experiment --experiment dropout --stage evaluate
```

### Batch Normalisation Experiment

```powershell
python -m src.training.run_experiment --experiment batchnorm --stage train
python -m src.training.run_experiment --experiment batchnorm --stage evaluate
```

These commands describe reproducible execution procedures. Completed experiments should not be rerun over existing output directories. The current implementation protects existing outputs from accidental overwriting.

### Smoke Tests

```powershell
python -m src.training.train --smoke
python -m src.training.evaluate --smoke
```

### Automated Regression Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The complete test suite requires the locally prepared dataset, generated manifests, consolidated audit summary and original trained checkpoints.

## 11. Experimental Output Files

### Baseline

`results/baseline/`

### Dropout

`results/ablation/dropout/`

### Batch Normalisation

`results/ablation/batchnorm/`

Each experiment contains its training configuration, epoch history, training summary, classification report, confusion matrix, evaluation summary and performance curves.

### Consolidated Comparison

`results/comparison/member2/`

Generated files:

- `model_comparison.csv`
- `per_class_comparison.csv`
- `validation_accuracy_comparison.png`
- `validation_loss_comparison.png`
- `validation_macro_f1_comparison.png`
- `per_class_f1_comparison.png`
- `comparison_summary.json`

The consolidated audit verified all three experiment configurations, dataset manifest fingerprints, epoch histories, selected epochs and confusion-matrix-derived metrics.

Checkpoint SHA-256 fingerprints were also recorded.

## 12. Checkpoint Management

The trained model checkpoints are stored locally:

- `checkpoints/baseline/best_model.pth`
- `checkpoints/dropout/best_model.pth`
- `checkpoints/batchnorm/best_model.pth`

Each checkpoint contains the model state dictionary, optimizer state, selected epoch, architecture identifier, class mapping information, preprocessing configuration and validation metrics.

Checkpoint files are excluded from Git and must be transferred separately to authorised group members.

Checkpoint integrity can be verified against the SHA-256 fingerprints recorded in `results/comparison/member2/comparison_summary.json`.

## 13. Testing and Verification

The final combined regression suite successfully completed 17 automated tests on CUDA.

| Test suite | Passed | Failed |
|---|---:|---:|
| Member 1 | 6 | 0 |
| Member 2 | 11 | 0 |
| Total | 17 | 0 |

**Execution duration:** 8.247 seconds.

The tests verified:

- Training configuration compatibility.
- Experiment registration.
- Model architectures and parameter counts.
- Shared initial parameter consistency.
- Dropout training and evaluation behaviour.
- Batch normalisation running statistics.
- Classification metric calculations.
- Actual optimizer updates.
- Validation state protection.
- Dataset manifest integrity.
- Saved checkpoint integrity and restored inference.

## 14. Limitations

The experiments were conducted using a single random seed and one validation partition. Statistical significance and variability across independent training runs were not established.

The validation dataset was used for checkpoint selection; consequently, its results should not be presented as independent test performance.

Dataset partition verification established file-path separation but did not establish image-content uniqueness or subject-level independence.

The selected dropout and batch normalisation settings were not exhaustively optimised.

Training-mode performance metrics are affected by dropout and batch normalisation behaviour, limiting direct interpretation of training–validation accuracy gaps.

The baseline training duration was affected by an unusually long first epoch. Therefore, the observed training durations are not sufficient to establish comparative computational efficiency.

The dataset labels represent facial expressions and should not be interpreted as reliable measurements of an individual's internal emotional state.

## 15. Handover to Member 3

Member 3 should reuse the existing data partition, preprocessing configuration, training engine, baseline architecture and experimental selection criterion.

The remaining planned ablation strategies are:

1. Data augmentation.
2. Class-weighted loss for class imbalance.

Each strategy should initially be evaluated independently against the baseline under the same training budget and validation protocol.

The final model should be selected only after all planned strategies have been evaluated.

The reserved test dataset must remain unused during model development and selection. Final held-out evaluation should be conducted under a coordinated group evaluation protocol after model selection has been completed.

## 16. Completion Status

- Baseline CNN training and validation evaluation: completed.
- Dropout ablation experiment: completed.
- Batch normalisation ablation experiment: completed.
- Consolidated comparison and integrity audit: completed.
- Automated regression testing: completed.
- Final group model selection: pending.
- Held-out test evaluation: pending.
- Real-time webcam integration: pending.

Member 2's experimental development and verification responsibilities have been completed successfully.