# PlantDoctor — Project Scope

> **Phase 1 draft.** See the [current implementation](../../README.md) for the shipped features and measured results.

## 1. Scope Overview

## 2. In-Scope Capabilities

    Single-leaf classification
    Plant species prediction
    Disease classification
    Healthy status
    Top-k predictions
    Uncertainty warnings
    Model evaluation
    Gradio application
    Reusable inference

## 3. Out-of-Scope Capabilities

    Object detection
    Disease segmentation
    Multiple diseases per image
    Disease severity estimation
    Pesticide recommendations
    Definitive diagnosis
    Mobile application
    User accounts
    Database infrastructure

## 4. Completion Levels

    Functional MVP
        CNN, MobileNetV2, Evaluation, Inference, Gradio

    Professional Portfolio
        W&B, EfficientNet-B0, Calibration, Grad-CAM, CI, Docker

    Advanced Extensions
        DVC, ONNX, Quantization, Advanced Monitoring

## 5. Assumptions

    PlantVillage contains suitable labeled leaf images.
    Each supported image has one target class.
    Transfer learning may improve classification performance.
    Independent field data may be available for evaluation.

## 6. Constraints

    Local GPU memory is limited to 4 GB.
    System RAM is limited to 16 GB.
    The current PyTorch environment is CPU-only.
    Initial cloud expenditure is limited to $0.

## 7. Scope Change Policy

    any proposed scope change must document:
    The problem being addressed.
    Expected benefits.
    Additional implementation effort.
    Computational requirements. Effect on existing requirements.
    Decision and justification.
