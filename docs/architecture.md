# System architecture

## Overview

```mermaid
flowchart TB
  subgraph offline["Offline training"]
    A[(PlantVillage)] --> B["Prepare labeled images"] --> C["Fine-tune MobileNetV2"]
  end
  C --> D[("best_plant_doctor.pth<br/>Weights and class names")]
  subgraph online["Gradio application"]
    E["User"] -->|Leaf image| F["Gradio UI"]
    F -->|Image path| G["PyTorch inference"]
    G -->|Top 3 predictions| F
    F -->|Class, confidence and status| E
  end
  D -->|Load once at startup| G
  classDef saved fill:#d9f5e8,stroke:#168264,color:#104837
  class D saved
```

## Training pipeline

```mermaid
flowchart TB
  A[(PlantVillage)] --> B["Map class folders to labels"]
  B --> C{"Stratified split"}
  C --> D["70% training<br/>Flips, rotation and color jitter"]
  C --> E["15% validation<br/>No augmentation"]
  C --> F["15% test<br/>Held out"]
  D --> G["Resize to 224 × 224, convert to tensors and normalize<br/>Separate data loaders • batch size 32"]
  E --> G
  G --> H["MobileNetV2 with ImageNet weights"]
  H --> I["Stage 1 • Train classifier only<br/>Learning rate 0.001"]
  I --> J["Stage 2 • Unfreeze blocks 15 onward<br/>Learning rate 0.0001"]
  J --> K["Stage 3 • Unfreeze blocks 11 onward<br/>Learning rate 0.00001"]
  I & J & K -.-> L["Save the lowest validation loss across all stages"]
  L --> M[("best_plant_doctor.pth")]
  M --> N["Final validation loss and accuracy"]
  F --> O["evaluate.py • Test metrics and duplicate audit"]
  M --> O
  classDef saved fill:#d9f5e8,stroke:#168264,color:#104837
  class M saved
```

Each stage runs for up to 10 epochs and stops early if validation loss fails to improve for three consecutive epochs. At the end of each stage, the training script restores the checkpoint with the lowest validation loss across all stages so far.

The training script reports validation loss and accuracy. Run `python evaluate.py --split test` to measure test performance. Add `--exclude-overlaps` to exclude exact duplicates from the test results.

## Inference pipeline

```mermaid
flowchart TB
  A[("best_plant_doctor.pth")] --> B["Restore weights and class names<br/>Set MobileNetV2 to evaluation mode"]
  C["Uploaded image path"] --> D["Verify image and convert to RGB"]
  D --> E["Resize to 224 × 224 and normalize<br/>Input tensor 1 × 3 × 224 × 224"]
  E --> F["MobileNetV2 forward pass"]
  B --> F
  F --> G["Softmax probabilities"]
  G --> H["Rank top 3 and map indices to class names"]
  H --> I{"Highest score ≥ 70%?"}
  I -->|Yes| J["Prediction Available"]
  I -->|No| K["Low Confidence"]
  J & K --> L["Show predicted class, confidence and top 3"]
  style K fill:#fff0d8,stroke:#b67214,color:#653b08
```

## Prediction workflow

```mermaid
sequenceDiagram
  actor U as User
  participant A as Gradio
  participant P as Inference
  participant M as MobileNetV2
  A->>P: load_model() at startup
  P->>M: Restore best checkpoint
  M-->>A: Model ready
  loop Each request
    U->>A: Click Classify leaf
    alt No upload
      A-->>U: Request a leaf image
    else Image supplied
      A->>P: predict_image(path, model)
      alt Invalid image or processing error
        P-->>A: Error
        A-->>U: Show an upload error
      else Valid image
        P->>M: Preprocessed tensor
        M-->>P: Class scores
        P-->>A: Best class, confidence and top 3
        A-->>U: Results with warning if below 70%
      end
    end
  end
```

## System components

```mermaid
flowchart TB
  A[(PlantVillage)] --> B["EDA.py<br/>Class counts, integrity and duplicates"]
  A --> C["data_pipeline.py<br/>Data loaders and class names"]
  C --> D["transfer_learning.py<br/>Frozen backbone"]
  C --> E["training_finetuning.py<br/>Progressive unfreezing"]
  D --> F[("mobilenetv2_plant_doctor.pth")]
  E --> G[("best_plant_doctor.pth")]
  G -->|Weights and labels| H["inference.py<br/>load_model and predict_image"]
  I["app.py<br/>Gradio and diagnose_plant"] -->|Request| H
  H -->|Ranked predictions| I
  classDef saved fill:#d9f5e8,stroke:#168264,color:#104837
  class G saved
```

The baseline and fine-tuning scripts each start from ImageNet weights and save new checkpoints in `checkpoints/`. The Gradio app loads `best_plant_doctor.pth` from the repository root, so retraining leaves the bundled model unchanged.
