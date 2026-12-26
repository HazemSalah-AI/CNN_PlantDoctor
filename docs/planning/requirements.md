# PlantDoctor — Project Requirements

> **Phase 1 draft.** See the [current implementation](../../README.md) for the shipped features and measured results.

## Document Information

- Project: PlantDoctor
- Version: 0.1.0
- Status: Draft
- Author: Hazem Salah
- Last Updated: 2026-12-17

## 1. Project Overview

    PlantDoctor is an end-to-end computer vision system
    designed to classify plant leaf images into supported
    healthy and disease categories.

    The system will use PyTorch-based convolutional neural
    networks and transfer learning to develop a lightweight
    image classification solution.

## 2. Problem Statement

    Plant diseases negatively affect agricultural productivity and crop quality. Early disease identification is essential to reduce crop losses and improve disease management.

    Identifying plant diseases through visual inspection can be challenging because different diseases may produce similar symptoms. Variations in lighting, image quality, and disease severity can also make accurate identification difficult.

    PlantDoctor proposes a Computer Vision solution that uses a pre-trained MobileNetV2 model and Transfer Learning to classify plant leaf images into healthy and disease categories. The model will be implemented using PyTorch and trained on the PlantVillage dataset. Users can upload leaf images through a web interface and receive predictions with confidence scores.

    However, the system cannot guarantee accurate predictions under all real-world conditions, particularly when encountering unseen diseases, poor-quality images, or complex backgrounds. Its performance depends on the quality and diversity of the training data. Therefore, PlantDoctor is intended to support disease identification rather than replace professional agricultural diagnosis.

## 3. Machine Learning Problem

    The dataset is defined as:

    $$
    D = \{(x_i, y_i)\}_{i=1}^{N}
    $$

    Where:

    - $N$: Number of labeled images.
    - $x_i \in \mathbb{R}^{3 \times 224 \times 224}$: Preprocessed RGB image.
    - $y_i \in \{0, 1, \ldots, C-1\}$: Target class index.
    - $C = 38$: Initial number of classes, subject to dataset verification.

    ### 3.3 Model Definition

    MobileNetV2 maps each input image to a vector of raw logits:

    $$
    f_\theta: \mathbb{R}^{3 \times 224 \times 224}
    \rightarrow \mathbb{R}^{C}
    $$

    $$
    z = f_\theta(x)
    $$

    Where $\theta$ represents the model parameters and $z$ contains one logit per class.

    ### 3.4 Loss Function

    The model shall be trained using Cross-Entropy Loss:

    $$
    \mathcal{L}(\theta) =
    -\frac{1}{N}\sum_{i=1}^{N}\log(p_{i,y_i})
    $$

    Where $p_{i,y_i}$ is the predicted probability of the correct class for sample $i$.

    The training objective is:

    $$
    \theta^* = \arg\min_\theta \mathcal{L}(\theta)
    $$

    PyTorch implementation:

    ```python
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(logits, labels)
    ```

    CrossEntropyLoss receives raw logits and integer class
    indices. Softmax must not be applied before computing
    the loss.

## 4. Project Objectives

    Develop a reproducible image classification pipeline.- Establish meaningful baseline models.- Investigate the effectiveness of transfer learning.- Evaluate performance across supported classes.- Develop a reusable inference pipeline.- Communicate model uncertainty and limitations.- Deploy a functional Gradio demonstration.

## 5. Intended Users and Use Cases

    Intended Users

    Farmers.

    Agricultural specialists.

    Agricultural students.

    Researchers.

    Individuals interested in plant health.

    Use Cases

    Identify potential plant diseases from leaf images.

    Classify leaves into supported healthy or disease categories.

    Support preliminary plant disease screening.

    Demonstrate the application of deep learning in agriculture.

## 6. Input Specification

    ### 6.1 Input Requirements

        The system shall accept plant leaf images through the Gradio web interface.

        | Property | Specification |
        |---|---|
        | Input Type | Plant leaf image |
        | Supported Formats | JPEG, JPG, PNG |
        | Color Mode | RGB (3 channels) |
        | Model Input Resolution | 224 × 224 pixels |
        | Input Method | Image upload |
        | Images per Request | 1 |
        | Batch Inference | Outside MVP scope |

    ### 6.2 Input Validation

        The system shall:

        - Validate image format and dimensions.
        - Detect empty, corrupted, or unreadable images.
        - Handle invalid inputs gracefully.

        Semantic validation and detection of unsupported plants,
        diseases, or non-plant images are outside the MVP scope.

    ### 6.3 Image Preprocessing

        The preprocessing pipeline shall:

        1. Decode the image and convert it to RGB.
        2. Resize or crop the image to 224 × 224.
        3. Convert the image to a PyTorch tensor.
        4. Apply normalization compatible with pre-trained MobileNetV2 weights.
        5. Add a batch dimension when required.

        Validation, testing, and inference shall use consistent,
        deterministic preprocessing without training augmentation.

    ### 6.4 Tensor Shapes and Data Types

        The system shall follow the PyTorch channels-first convention.

        | Tensor | Shape | Data Type |
        |---|---|---|
        | Single Image | (3, 224, 224) | torch.float32 |
        | Input Batch | (B, 3, 224, 224) | torch.float32 |
        | Target Labels | (B,) | torch.int64 |
        | Output Logits | (B, C) | torch.float32 |

        Where:

        - B: Batch size.
        - C: Number of classes (38 initially).

        For single-image inference:

        - Input shape: (1, 3, 224, 224)
        - Output shape: (1, 38)

        ### 6.5 Target Labels

        Each image shall have a single integer class index:

        $$
        y_i \in \{0, 1, \ldots, C-1\}
        $$

        Labels shall use `torch.int64` rather than one-hot encoding.

        A consistent class-to-index mapping shall be established
        during dataset inspection, saved, and reused across
        training, validation, testing, and inference.

## 7. Output Specification

    ### 7.1 Model Output

        The model shall produce raw logits of shape `(B, C)`,
        where `B` is the batch size and `C` is the number of classes.

        During inference, Softmax shall convert logits into
        normalized class probabilities:

        $$
        p_k = \frac{e^{z_k}}{\sum_{j=1}^{C} e^{z_j}}
        $$

        The system shall use Top-1 prediction:

        $$
        \hat{y} = \arg\max_k p_k
        $$

        The confidence score is defined as:

        $$
        s = \max_k p_k
        $$

    ### 7.2 Output Requirements

        | Output | Data Type |
        |---|---|
        | Predicted Class Index | Integer |
        | Predicted Class | String |
        | Plant Species | String |
        | Health Condition | String |
        | Confidence Score (0–1) | Float |
        | Health Status (Healthy/Diseased) | String |
        | Low-Confidence Warning | Boolean |

        Plant species, health condition, and health status shall
        be derived from the predicted class taxonomy.

        The user interface shall display only the Top-1 prediction
        with its confidence percentage.

    ### 7.3 Confidence Threshold

        The initial confidence threshold is:

        $$
        \tau = 0.80
        $$

        If the confidence score is below 80%, the system shall
        display the prediction alongside a low-confidence warning
        rather than reject it.

        The threshold shall be configurable and validated
        during model evaluation.

        ### 7.4 Output Example

        ```text
        Plant: Tomato
        Prediction: Early Blight
        Confidence: 92%
        Status: Diseased
        Low-Confidence Warning: No
        ```

    ### 7.5 Prediction Limitations

        Softmax confidence does not guarantee prediction correctness.

        The model may produce incorrect predictions when processing:

        - Unsupported plants or unseen diseases.
        - Non-plant or poor-quality images.
        - Images containing multiple diseases.
        - Out-of-distribution (OOD) images.

        The confidence threshold is not an OOD detection mechanism.

        PlantDoctor shall support preliminary disease identification
        rather than replace professional agricultural diagnosis.

## 8. Assumptions and Constraints

    Assumptions

    Training images contain valid class labels.

    Each image represents a single target class.

    Supported classes are represented in the training dataset.

    Input images primarily contain plant leaves.

    Constraints

    Limited computational resources.

    Limited training dataset diversity.

    Potential class imbalance.

    Differences between controlled and real-world images.

    Unsupported plants and diseases.

    Limited ability to recognize multiple diseases within a single image.

## 9. Supported Classes and Label Taxonomy

    Dataset: PlantVillage.

    Selected configuration: Color/RGB (proposed).

    Reported image count: 20,603.

    Reported combined classes: 15.

    The supported classes will be derived from the selected PlantVillage dataset.

    Each class shall represent a combination of plant species and health condition.

    Example classes:

    Tomato — Healthy.

    Tomato — Early Blight.

    Tomato — Late Blight.

    Potato — Healthy.

    Potato — Early Blight.

    Apple — Apple Scab.

    The final class list and class-to-index mapping shall be established after dataset inspection and maintained consistently throughout training, evaluation, and inference.

## 10. Functional Requirements

    ID Functional Requirement Priority Verification
FR-01 Accept JPEG and PNG image uploads P0 Valid upload test
FR-02 Validate image integrity P0 Corrupted image test
FR-03 Reject oversized images P0 File size boundary test
FR-04 Convert valid images to RGB P0 Grayscale/RGBA test
FR-05 Apply deterministic preprocessing P0 Transform consistency test
FR-06 Predict one supported class P0 Model inference test
FR-07 Return the predicted plant species P0 Taxonomy mapping test
FR-08 Return the predicted disease category P0 Taxonomy mapping test
FR-09 Return healthy or diseased status P0 Status mapping test
FR-10 Return prediction confidence P0 Probability output test
FR-11 Return Top-3 predictions P0 Top-k test
FR-12 Display uncertainty warnings P0 Warning policy test
FR-13 Display supported classes and limitations P0 UI inspection
FR-14 Load and reuse model artifacts P0 Model initialization test
FR-15 Display meaningful error messages P0 Invalid input test
FR-16 Support calibrated probabilities P1 Calibration evaluation
FR-17 Display optional Grad-CAM visualization P2 Visualization integration test

## 11. Non-Functional Requirements

    ID Category Proposed Requirement Priority
NFR-01 Performance CPU inference p95 latency ≤ 1,000 ms P0
NFR-02 Efficiency Final model artifact ≤ 25 MB P0
NFR-03 Reliability No unhandled errors in defined invalid-input tests P0
NFR-04 Reproducibility Record dataset, configuration, environment and seed versions P0
NFR-05 Maintainability Separate data, training, evaluation, inference and UI logic P0
NFR-06 Testability All essential automated tests pass P0
NFR-07 Portability Support CPU-only inference P0
NFR-08 Security Accept only validated supported image formats P0
NFR-09 Resource limits 10 MB upload limit and 20-megapixel decoded image limit P0
NFR-10 Privacy No unnecessary persistent retention of uploaded images P0
NFR-11 Transparency Publish model limitations and supported classes P0
NFR-12 Consistency Identical class mappings across the system P0
NFR-13 Usability Display understandable results and error messages P0

## 12. References

    PlantVillage Dataset.
