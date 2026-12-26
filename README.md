# Plant Doctor

[![Tests](https://github.com/HazemSalah-AI/CNN_PlantDoctor/actions/workflows/tests.yml/badge.svg)](https://github.com/HazemSalah-AI/CNN_PlantDoctor/actions/workflows/tests.yml)

Plant Doctor ranks the three most likely conditions in a photo of a **tomato, potato or pepper leaf**. It runs locally with a fine-tuned MobileNetV2, PyTorch and Gradio. The repository includes the trained weights and all 15 class labels.

[Run locally](#run-locally) · [Results](#results) · [Architecture](docs/architecture.md) · [Train and evaluate](docs/training.md)

## Run locally

Use Python 3.11. A CPU is enough for inference. You can try the app without downloading PlantVillage.

```bash
git clone https://github.com/HazemSalah-AI/CNN_PlantDoctor.git
cd CNN_PlantDoctor
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal, upload a photo of one leaf and click **Classify leaf**. The app shows a warning when the top score falls below 70%.

For the command line, run `python inference.py` and enter an image path. To integrate the model into a Python project, load it once and reuse it across images.

```python
from inference import load_model, predict_image

model = load_model()
result = predict_image("leaf.jpg", model, top_k=3)
for prediction in result["top_k_predictions"]:
    print(prediction["class_name"], prediction["confidence"])
```

## Results

I compared two saved MobileNetV2 checkpoints on the same 3,096 validation images from PlantVillage. Fine-tuning improved accuracy by **4.68 percentage points**. The biggest class-level improvement was for tomato early blight, whose F1 rose from 81.65% to 94.63%.

| Model | Validation accuracy | Macro F1 | Cross-entropy |
| --- | ---: | ---: | ---: |
| Frozen backbone | 93.99% | 93.78% | 0.20436 |
| Three-stage fine-tuning | **98.68%** | **98.40%** | **0.03901** |

![The five largest validation F1 improvements were for tomato early blight, late blight, target spot, leaf mold and Septoria leaf spot.](docs/validation.png)

After excluding five byte-identical duplicates, the selected checkpoint correctly classified **3,062 of 3,091 test images (99.06%)**. The [evaluation report](docs/results.md) covers the duplicate audit, class-level errors and limits of this result.

## How it works

- **Data.** The [pipeline](data_pipeline.py) splits 20,638 images by class into training, validation and test sets. Only training images receive random flips, rotation and color jitter.
- **Training.** The [fine-tuning script](training_finetuning.py) trains the head first, then progressively unfreezes deeper feature blocks. It saves the weights with the lowest validation loss.
- **Inference.** The [predictor](inference.py) verifies the image, converts it to RGB, resizes it to 224 × 224, applies ImageNet normalization and ranks softmax scores. It reads the class order from the checkpoint.

## What the scores mean

The model always selects from its [15 known labels](docs/classes.csv). It can give a high score to an unsupported plant, disease or unrelated image. The 70% warning is a heuristic. Scores have not been calibrated, and performance on independent field photos remains unmeasured.

Use the app for learning and experimentation. Consult an agricultural specialist before making treatment decisions.

## Development

Run `python -m unittest discover -s tests -v` to check image validation, preprocessing, confidence handling and a forward pass through the shipped model. These tests run without the training dataset.

See the [training guide](docs/training.md) for setup and the [architecture diagrams](docs/architecture.md) for data flow. The [original planning notes](docs/planning/) preserve the initial requirements and proposed experiments.

Built by [Hazem Salah](https://github.com/HazemSalah-AI) as a university AI project.
