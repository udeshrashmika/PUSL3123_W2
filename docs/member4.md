# Member 4 - Real-Time Facial Expression Classification

**Module** ? PUSL3123 AI and Machine Learning

**Project** ? FER2013 Facial Expression Recognition

**Contribution** ? Application development, integration,
deployment and performance evaluation

**GitHub username** ? chathu005

---

## 1. Individual Responsibilities

Member 4 developed the real-time desktop application
for the selected FER2013 convolutional neural network.

The main responsibilities included:

- Preparing a CPU-compatible execution environment.
- Integrating the selected trained checkpoint.
- Implementing live webcam capture.
- Implementing frontal face detection.
- Connecting face crops to the existing preprocessing pipeline.
- Performing seven-class facial expression classification.
- Developing the graphical application interface.
- Measuring application performance.
- Creating automated regression tests.
- Preparing installation and technical documentation.

The application reuses the research and implementation
contributions of the other group members.

No additional model training was performed during
application development.

---

## 2. Development Environment

| Component | Specification |
|---|---|
| Operating system | Windows 11 Home Single Language |
| Architecture | 64-bit |
| Processor | 13th Gen Intel Core i5-1335U |
| Physical CPU cores | 10 |
| Logical processors | 12 |
| Available system RAM | Approximately 7.69 GiB total |
| Graphics | Intel UHD Graphics |
| Camera | Integrated webcam |
| Python | 3.14.11 |
| PyTorch | 2.14.1+cpu |
| Torchvision | 0.29.1+cpu |
| OpenCV package | 4.13.0.92 |
| NumPy | 2.5.5 |
| Pillow | 13.0.0 |
| Execution device | CPU |

The development laptop did not have an NVIDIA CUDA
device available. The application therefore uses
CPU-based inference.

This demonstrates execution on a laptop without a
dedicated NVIDIA GPU.

OpenCV 4.13.0.92 was selected following a compatibility
issue with the initially installed OpenCV 5.1.0.95
package, where CascadeClassifier was unavailable.

The tested CPU dependencies are recorded in
[requirements-member4.txt](../requirements-member4.txt).

---

## 3. Application Architecture

The application separates camera management, face
detection, classification and graphical rendering.

```mermaid
flowchart TD
    A[Webcam capture] --> B[Frame mirroring]
    B --> C[Grayscale conversion]
    C --> D[Haar cascade face detection]
    D --> E{Faces detected?}
    E -->|Yes| F[Extract face regions]
    F --> G[Existing preprocessing pipeline]
    G --> H[Trained baseline CNN]
    H --> I[Softmax class scores]
    I --> J[Graphical interface]
    E -->|No| J
    J --> K{Exit requested?}
    K -->|No| A
    K -->|Yes| L[Release camera resources]
```

The trained model and face detector are initialized
once when the application starts.

Detected face regions are processed together in a
single inference batch where multiple faces are present.

---

## 4. Implementation Files

| File | Responsibility |
|---|---|
| [config.py](../src/application/config.py) | Shared configuration |
| [model_loader.py](../src/application/model_loader.py) | Model verification and loading |
| [webcam.py](../src/application/webcam.py) | Camera management |
| [face_detector.py](../src/application/face_detector.py) | Face detection and cropping |
| [emotion_predictor.py](../src/application/emotion_predictor.py) | Facial expression classification |
| [display.py](../src/application/display.py) | Graphical interface |
| [main.py](../src/application/main.py) | Application integration |
| [benchmark.py](../src/application/benchmark.py) | Performance measurements |
| [test_member4.py](../tests/test_member4.py) | Automated regression testing |

The application package also contains an `__init__.py`
file to support Python package imports.

---

## 5. Trained Model Integration

The application uses the original baseline CNN developed
by Member 1, trained by Member 2 and selected by Member 3.

| Property | Value |
|---|---|
| Architecture | Baseline CNN |
| Selected epoch | 11 |
| Total parameters | 1,199,495 |
| Input channels | 1 |
| Input resolution | 48 x 48 |
| Output classes | 7 |
| Selection metric | Validation Macro F1 |
| Validation Macro F1 | 0.502398 |
| Execution mode | Evaluation |
| Gradient calculation | Disabled |

### Checkpoint location

```text
checkpoints/baseline/best_model.pth
```

### Expected checkpoint SHA-256

```text
10e8fa2b089adb412cea1a2709a708a73be89608eef19cc081ccf695bb98832e
```

The loader checks the checkpoint fingerprint, model
name, selected epoch, training run type and parameter
count before inference.

Model weights are restored using strict state dictionary
loading with CPU mapping and restricted weights loading.

The original trained weights remain unchanged.

### Existing experimental evidence

The previously completed held-out evaluation by Member 3
reported the following results.

| Metric | Result |
|---|---:|
| Test samples | 7,178 |
| Correct predictions | 3,666 |
| Incorrect predictions | 3,512 |
| Test accuracy | 51.07% |
| Macro precision | 51.52% |
| Macro recall | 49.13% |
| Macro F1 | 50.12% |
| Weighted F1 | 51.49% |

Source: [Final test evaluation](../results/test/evaluation_summary.json).

These measurements describe performance on the FER2013
held-out test partition. Webcam classification accuracy
was not independently measured.

---

## 6. Webcam Integration

OpenCV VideoCapture provides live camera frames.

| Setting | Configuration |
|---|---|
| Camera index | 0 |
| Requested width | 640 pixels |
| Requested height | 480 pixels |
| Observed resolution | 640 x 480 |
| Preview mirroring | Enabled |
| Image recording | Disabled |
| Video recording | Disabled |

The webcam module checks camera availability and rejects
unsuccessful frame reads.

A context manager releases the camera when execution
finishes or an exception occurs.

The application also closes OpenCV display windows
during cleanup.

---

## 7. Face Detection

The application uses the OpenCV frontal face Haar
cascade detector.

| Parameter | Value |
|---|---|
| Cascade | haarcascade_frontalface_default.xml |
| Scale factor | 1.1 |
| Minimum neighbours | 5 |
| Minimum face size | 60 x 60 pixels |
| Multiple face support | Enabled |

Each detected bounding box contains its horizontal and
vertical coordinates, width and height.

Face extraction clips bounding boxes to valid image
boundaries before extracting grayscale crops.

When no faces are detected, the application displays
a corresponding message and avoids CNN inference.

The detector can produce missed detections and false
positives depending on lighting, face orientation,
occlusion and background patterns.

---

## 8. Image Preprocessing

Member 4 reused Member 1's preprocessing implementation
to preserve compatibility with the trained network.

[Original preprocessing module](../src/data/preprocessing.py)

The processing sequence consists of:

1. Capture the webcam frame.
2. Mirror the camera image.
3. Convert the frame to grayscale.
4. Detect frontal face regions.
5. Extract the grayscale face crops.
6. Convert each crop into a Pillow image.
7. Resize to 48 x 48 pixels.
8. Convert to a floating-point tensor.
9. Apply the original normalization configuration.
10. Add the batch dimension.

| Parameter | Value |
|---|---|
| Tensor data type | float32 |
| Normalization mean | 0.5 |
| Normalization standard deviation | 0.5 |
| Pixel range | -1 to +1 |
| Single input shape | [1, 1, 48, 48] |

No training augmentation is applied during inference.

---

## 9. Expression Classification

The trained network returns seven raw logits.

Softmax converts the logits into normalized class
scores. The highest-scoring class is displayed as
the predicted facial expression.

| Class index | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

The predictor returns:

- Predicted class index.
- Predicted class label.
- Highest softmax score.
- All seven class scores.

The model supports batched inference when multiple
face regions are detected.

The displayed scores have not undergone probability
calibration. They should be interpreted as model
outputs and do not establish an individual's actual
emotional or psychological state.

---

## 10. Graphical User Interface

The desktop interface was implemented using OpenCV
drawing functions and NumPy image arrays.

The interface provides:

- Live camera preview.
- Face bounding boxes.
- Predicted facial expression labels.
- Predicted class scores.
- Seven-class horizontal score bars.
- Live frame rate display.
- Detected face count.
- CPU execution indicator.
- No-face detection message.
- Keyboard exit controls.

The interface uses a 1024 x 620 rendering canvas.

When multiple faces are detected, bounding boxes and
predictions are displayed for each face. The detailed
score panel represents the largest detected face.

The application preserves the preview aspect ratio
when camera resolutions differ.

### Controls

| Control | Action |
|---|---|
| Q | Exit application |
| ESC | Exit application |
| Window close button | Request application exit |

---

## 11. Installation and Execution

The following commands target the tested Windows
PowerShell environment with Python 3.14 x64.

### Clone the repository

```powershell
git clone https://github.com/udeshrashmika/PUSL3123_W2.git
Set-Location PUSL3123_W2
```

### Create a virtual environment

```powershell
python -m venv .venv
```

### Install CPU PyTorch

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

### Install application dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-member4.txt
.\.venv\Scripts\python.exe -m pip check
```

### Verify checkpoint availability

```powershell
Test-Path .\checkpoints\baseline\best_model.pth
```

This command must return True before launching the
application.

If the checkpoint is absent, obtain the original
selected checkpoint from the group handover and place
it at the documented location.

### Run the application

```powershell
.\.venv\Scripts\python.exe -m src.application.main
```

The application requires a working webcam and camera
access permissions.

The original training dataset is unnecessary for
running the application.

---

## 12. Automated Regression Testing

Member 4 implemented 20 automated regression tests
using Python unittest.

### Execute the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_member4.py" -v
```

### Recorded test results

| Test | Result |
|---|---|
| Application configuration | Passed |
| Class mapping | Passed |
| Checkpoint integrity | Passed |
| Invalid checkpoint rejection | Passed |
| Model architecture | Passed |
| CPU inference | Passed |
| Face detector initialization | Passed |
| Face cropping and boundaries | Passed |
| Image preprocessing | Passed |
| Expression prediction | Passed |
| Multiple-face prediction | Passed |
| Invalid input rejection | Passed |
| Repeatable predictions | Passed |
| Webcam resource management | Passed |
| Camera failure handling | Passed |
| Graphical interface | Passed |
| Prediction display | Passed |
| Benchmark output files | Passed |
| Benchmark consistency | Passed |
| Research record integrity | Passed |

| Measurement | Result |
|---|---:|
| Tests executed | 20 |
| Tests passed | 20 |
| Failures | 0 |
| Errors | 0 |
| Observed execution time | 1.000 seconds |

Camera resource tests use mocked camera objects.

Hardware operation was separately checked through
live webcam integration and benchmarking.

The automated tests require the selected checkpoint
and recorded application benchmark files.

---

## 13. Performance Benchmarking

A dedicated benchmark module was implemented to
measure application performance on the development
laptop.

### Experimental configuration

- Intel Core i5-1335U processor.
- CPU-only PyTorch inference.
- Integrated webcam.
- 640 x 480 camera resolution.
- Five-second warm-up period.
- Sixty-second measurement period.
- Live face detection and graphical rendering.
- Original selected CNN checkpoint.

### Benchmark results

| Measurement | Observed result |
|---|---:|
| Measurement duration | 60.0458 seconds |
| Frames processed | 793 |
| Frames containing detections | 775 |
| Frames without detections | 18 |
| Total expression predictions | 780 |
| Maximum simultaneous detections | 2 |
| Average application FPS | 13.2066 |
| Frames containing detections (%) | 97.7301 |
| Average complete frame time | 75.6975 ms |
| Average capture time | 3.42 ms |
| Average face detection time | 37.2938 ms |
| Mean prediction batch time | 9.857 ms |
| Median prediction batch time | 7.5235 ms |
| 95th percentile prediction batch time | 22.843 ms |
| Average rendering time | 20.6644 ms |
| Average display time | 4.686 ms |

Prediction batch timing includes face cropping,
preprocessing and classification on frames containing
detections.

The processing-time comparison chart averages prediction
time across all frames, including zero prediction time
for frames without detections.

### Frame rate over time

![Application FPS](../results/application/fps_over_time.png)

### Prediction latency

![Inference latency](../results/application/inference_latency.png)

### Processing time comparison

![Processing time](../results/application/processing_time_comparison.png)

### Supporting evidence

- [Benchmark summary](../results/application/benchmark_summary.json)
- [Frame-level measurements](../results/application/performance_metrics.csv)

### Repeating the benchmark

```powershell
.\.venv\Scripts\python.exe -m src.application.benchmark
```

The benchmark protects existing output files against
accidental replacement. To repeat the measurement,
use a separate working copy with the existing five
benchmark outputs moved to a backup location first.

Allow the warm-up and measurement periods to complete
without closing the camera window.

---

## 14. Experimental Findings

The complete application achieved an average of
approximately 13.21 frames per second during the
recorded CPU benchmark.

Face detection was the largest measured processing
component, averaging approximately 37.29 milliseconds
per frame.

Graphical rendering required approximately 20.66
milliseconds per frame.

The prediction pipeline required approximately 9.86
milliseconds per detected frame on average.

These observations suggest that optimizing face
detection and rendering could improve application
throughput on this laptop.

### Development observations

| Development stage | Observed average FPS |
|---|---:|
| Webcam and face detection | 25.38 |
| Face detection and CNN preview | 19.33 |
| Initial complete GUI session | 11.83 |
| Dedicated application benchmark | 13.21 |

These sessions were conducted separately with different
durations and detection frequencies.

They provide descriptive development observations.
They do not establish controlled causal comparisons
between individual application components.

The application detected at least one face in
approximately 97.73% of benchmark frames.

This value describes detection frequency. Ground-truth
face annotations were unavailable for the webcam
session, so detection accuracy was not established.

---

## 15. Limitations

The following limitations should be considered when
interpreting the application results.

- The selected model achieved approximately 51.07%
  accuracy on the existing FER2013 held-out test set.
- Webcam classification accuracy was not measured
  against independently annotated ground truth.
- Lighting conditions may influence face detection
  and expression classification.
- The frontal Haar cascade may miss rotated or
  partially occluded faces.
- False-positive face detections remain possible.
- Webcam face crops may differ from training images.
- The classifier may produce unstable predictions
  across consecutive frames.
- Softmax scores have not been calibrated.
- Performance measurements were collected on one
  laptop during one dedicated benchmark session.
- Model performance across demographic groups was
  not independently evaluated.

Potential future improvements include temporal
prediction smoothing, alternative face detectors,
probability calibration and repeated benchmarks
under controlled conditions.

---

## 16. Privacy and Ethical Considerations

The application processes webcam frames locally.

The implemented application does not intentionally
save camera images, record video, transmit frames
to external services or identify individuals.

Benchmark reports contain timing and detection-count
measurements.

Participants should be informed and provide consent
before appearing in a demonstration.

The application classifies visible facial expression
patterns using the seven FER2013 categories.

Its predictions should not be treated as reliable
measurements of a person's internal emotional state,
intentions, mental health or behaviour.

The application is intended for educational
demonstration and research evaluation.

---

## 17. Reproducibility and Handover

The application reuses the existing project resources:

- [Member 1 technical handover](member1.md)
- [Member 2 technical handover](member2.md)
- [Member 3 technical handover](member3.md)
- [Final model selection](../results/selection/final_model.json)
- [Final held-out evaluation](../results/test/evaluation_summary.json)

The following resources support application deployment:

- Application source modules.
- Original selected baseline checkpoint.
- CPU dependency specification.
- Automated regression tests.
- Application benchmark measurements.
- Performance graphs.
- Installation and execution instructions.

The application does not require additional model
training or access to the original dataset.

The CPU environment was tested on Windows 11.
Other operating systems and hardware configurations
require separate verification.

---

## 18. Individual Contribution Summary

Member 4 integrated the selected FER2013 model into
a working real-time desktop demonstration.

The contribution included webcam management,
face detection, preprocessing integration, trained
model loading, expression classification, graphical
rendering, performance measurement, dependency
configuration and automated testing.

The original experimental model selection and
held-out evaluation were preserved.

All 20 Member 4 regression tests passed in the
recorded development environment.

The application completed the dedicated CPU benchmark
without recording webcam images or videos.

### Academic integrity

AI-assisted development was used to support implementation,
testing and documentation.

The group should ensure that the final submission
accurately declares AI assistance in accordance with
the applicable module requirements.
