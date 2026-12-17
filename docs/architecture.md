# PlantDoctor — System Architecture

## 1. Architecture Overview

## 2. Design Principles

    Separation of concerns.
    Reproducibility.
    Configuration-driven experimentation.
    Modular architecture.
    Leakage-aware data engineering.
    Independent inference logic.
    Hardware-aware development.
    Measurable optimization

## 3. High-Level System Diagram

```mermaid
flowchart TD

    subgraph DataEngineering
        RAW[Raw PlantVillage Dataset]
        VALID[Dataset Validation]
        MANIFEST[Dataset Manifest]
        EDA[Exploratory Data Analysis]
        SPLIT[Group-Aware Dataset Split]
        RAW --> VALID
        VALID --> MANIFEST
        MANIFEST --> EDA
        EDA --> SPLIT
        SPLIT --> TRAIN[Training Set]
        SPLIT --> VAL[Validation Set]
        SPLIT --> TEST[Locked Test Set]
    end

    subgraph Development
        TRAIN --> AUG[Training Transforms]
        VAL --> VTRANS[Evaluation Transforms]
        AUG --> TRAINER[PyTorch Training Pipeline]
        TRAINER --> CHECKPOINT[Candidate Checkpoints]
        CHECKPOINT --> VEVAL[Validation Evaluation]
        VTRANS --> VEVAL
        VEVAL --> SELECT[Model Selection]
        VEVAL --> TRACK[Experiment Tracking]
        TRAINER --> TRACK
        SELECT --> REL[Calibration and Reliability]
        VTRANS --> REL
        REL --> FROZEN[Freeze Model and Policies]
    end

    subgraph FinalEvaluation
        TEST --> TTRANS[Test Transforms]
        TTRANS --> FEVAL[Final Test Evaluation]
        FROZEN --> FEVAL
        FEVAL --> REPORT[Evaluation Report]
        FEVAL --> RELEASE[Release Decision]
    end
    
    subgraph Serving
        RELEASE --> ARTIFACT[Versioned Model Artifacts]
        ARTIFACT --> INFER[Inference Pipeline]
        INFER --> UI[Gradio Application]
        UI --> DEPLOY[Docker Deployment]
        DEPLOY --> MONITOR[Operational Monitoring]
        MONITOR -.-> RETRAIN[Future Retraining]
    end
```
![alt text](image-1.png)

## 4. Data Engineering Pipeline

```mermaid
flowchart TD
    USER[User Image Upload] --> UI[Gradio UI]
    UI --> VALIDATE[Image Validation]
    VALIDATE --> CHECK{Valid Image?}
    CHECK -->|No| ERROR[Error Response]
    CHECK -->|Yes| PREPROCESS[Deterministic Preprocessing]
    ARTIFACT[Versioned Model Artifact] --> MODEL[Loaded Model]
    PREPROCESS --> MODEL
    MODEL --> LOGITS[Output Logits]
    LOGITS --> PROB[Probability Estimation]
    PROB --> CAL[Calibration if Implemented]
    CAL --> MAP[Top-k and Class Mapping]
    MAP --> POLICY[Uncertainty Policy]
    POLICY --> RESULT[Prediction Response]
    RESULT --> UI
    ERROR --> UI
```
![alt text](image.png)

## 5. Model Development Pipeline


## 6. Evaluation and Model Selection

## 7. Inference Pipeline

![alt text](image-2.png)

## 8. Application Layer

## 9. Model Artifacts

## 10. Deployment Strategy

## 11. Component Responsibilities

![alt text](image-3.png)

## 12. Engineering Decisions

## 13. Future Extensions
