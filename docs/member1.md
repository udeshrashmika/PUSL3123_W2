# Member 1 - Technical Handover

## Assigned Responsibilities

Data preparation, exploratory data analysis, dataset
partitioning, preprocessing, PyTorch DataLoaders,
baseline CNN architecture and initial integration testing.

## Dataset Validation

| Measurement | Result |
|-------------|-------:|
| Original training images | 28709 |
| Original testing images | 7178 |
| Total inspected images | 35887 |
| Images passing configured checks | 35887 |
| Invalid images | 0 |

All inspected images passed decoding, resolution and
grayscale-mode validation.

These checks do not establish label correctness or
the absence of duplicate image content.

## Class Distribution

| Class | Label | Training | Validation | Testing |
|-------|------:|---------:|-----------:|--------:|
| Angry | 0 | 3196 | 799 | 958 |
| Disgust | 1 | 349 | 87 | 111 |
| Fear | 2 | 3277 | 820 | 1024 |
| Happy | 3 | 5772 | 1443 | 1774 |
| Neutral | 4 | 3972 | 993 | 1233 |
| Sad | 5 | 3864 | 966 | 1247 |
| Surprise | 6 | 2537 | 634 | 831 |
| Total | | 22967 | 5742 | 7178 |

## Class Imbalance

Majority class: Happy - 7215 original training images.

Minority class: Disgust - 436 original training images.

Majority-to-minority ratio: 16.55:1.

This observation motivates a controlled class imbalance
experiment during model improvement.

## Data Partition Configuration

- Stratified random split
- Training ratio: 80%
- Validation ratio: 20%
- Random seed: 42
- File path overlap: 0
- Missing original training paths: 0

## Preprocessing Configuration

- Grayscale conversion
- Resize to 48 x 48
- Tensor conversion
- Fixed normalisation mean: 0.5
- Fixed normalisation standard deviation: 0.5
- Output data type: float32
- Normalised range: -1 to +1

The normalisation constants are fixed configuration
values, not estimated dataset statistics.

## DataLoader Configuration

- Batch size: 64
- Training batches: 359
- Validation batches: 90
- Training shuffle: enabled
- Validation shuffle: disabled
- Number of workers: 0
- Drop last: disabled

## Baseline CNN Architecture

| Layer | Output | Parameters |
|-------|--------|-----------:|
| Conv2D 1 | 32 x 48 x 48 | 320 |
| MaxPool 1 | 32 x 24 x 24 | 0 |
| Conv2D 2 | 64 x 24 x 24 | 18496 |
| MaxPool 2 | 64 x 12 x 12 | 0 |
| Flatten | 9216 | 0 |
| Linear 1 | 128 | 1179776 |
| Linear 2 | 7 | 903 |
| Total | | 1199495 |

ReLU activation is used after both convolutional layers
and the first fully connected layer.

The model returns raw logits for CrossEntropyLoss.

## Integration Test Results

| Test | Result |
|------|--------|
| DataLoader integration | Passed |
| Model creation | Passed |
| CUDA forward pass | Passed |
| Cross-entropy loss | Passed |
| Backward gradient calculation | Passed |
| Validation forward pass | Passed |

Observed measurements:

- GPU: NVIDIA RTX 3050 6GB Laptop GPU
- Input batch shape: [64, 1, 48, 48]
- Output batch shape: [64, 7]
- Training batch loss: 1.9311676025390625
- Validation batch loss: 1.9354171752929688
- Peak PyTorch allocated GPU memory: 84.77 MiB

The loss values are from an untrained model during a
smoke test. They are not final experimental results.

### Automated Test Results

| Measurement | Result |
|-------------|--------|
| Test suite | tests/test_member1.py |
| Tests executed | 6 |
| Tests passed | 6 |
| Tests failed | 0 |
| Execution time | 8.221 seconds |
| Processing device | CUDA |
| Final status | PASSED |

Run the automated tests using:

    python -m unittest discover -s tests -p "test_member1.py" -v

These tests verify the functional integration of the
data pipeline and baseline CNN. They do not establish
classification accuracy or full-epoch training performance.


## Handover Instructions

Member 2 should reuse the existing training and validation
manifests, class mapping, preprocessing pipeline and
baseline CNN.

The next development stage is implementing and evaluating
the model training pipeline.

Model selection and hyperparameter tuning should use the
validation partition rather than the original test set.

## Outstanding Work

- Full-epoch model training
- Model checkpoint creation
- Classification performance evaluation
- Duplicate-content and subject-independence checks
- Group repository integration
- Confirmation of permitted AI usage

## Academic Integrity

This technical handover records observed development
results. AI-generated reference code was used during
development.

The final assessed implementation and report must comply
with the module's permitted AI usage and declaration rules.
