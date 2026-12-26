# Training and evaluation

Run the commands below from the repository root with Python 3.11. The [inference app](../README.md) already contains a trained model. Only analysis, retraining and evaluation need the image collection.

## Prepare the dataset

Install the additional dependencies.

```bash
python -m pip install -r requirements-training.txt
```

Place the **15-class color subset of PlantVillage** under `PlantVillageDataset/` or point `PLANTVILLAGE_DIR` at the directory containing the class folders. Use the exact labels and counts in the [class inventory](classes.csv). Other distributions may use different names, such as `Pepper__bell` instead of `Pepper`. Check these mappings before scoring a checkpoint.

```text
PlantVillageDataset/
├── Pepper___Bacterial_spot/
│   ├── ...jpg
│   └── ...jpg
├── Pepper___healthy/
├── Potato___Early_blight/
└── ...
```

For a dataset stored elsewhere, set the variable in the same terminal that runs Python.

```powershell
$env:PLANTVILLAGE_DIR = "D:\datasets\PlantVillageDataset"
```

```bash
export PLANTVILLAGE_DIR="$HOME/datasets/PlantVillageDataset"
```

The original dataset revision was not recorded. Matching folder counts alone cannot guarantee the same partition. Keep original filenames and avoid adding unrelated folders. The loader orders classes and paths case-insensitively and makes two stratified splits with seed 42.

## Inspect and score

| Command | What to check |
| --- | --- |
| `python EDA.py` | Review interactive plots, image integrity and duplicate groups. Local CSVs go to `output/eda/`. |
| `python data_pipeline.py` | Check label order, split sizes and the shape of a training batch. |
| `python evaluate.py` | Verify the bundled model on validation data. The reference loss rounds to 0.039008. |
| `python evaluate.py --split test` | Print the classification report and confusion matrix on the original test partition. |
| `python evaluate.py --split test --exclude-overlaps` | Hash the images and score only test files unique by content across the split history. |

The duplicate audit compares file bytes. Grouping images by physical leaf before training would provide a stronger check. Reserve test results for final reporting.

## Train a new model

Both scripts initialize MobileNetV2 from ImageNet weights. Torchvision needs network access on the first run unless the weights are already cached. Both use Adam, cross-entropy and batches of 32. CUDA is selected when available.

```bash
python transfer_learning.py
python evaluate.py --checkpoint checkpoints/mobilenetv2_plant_doctor.pth

python training_finetuning.py
python evaluate.py --checkpoint checkpoints/best_plant_doctor.pth
```

The baseline trains the classifier for 10 epochs with frozen backbone parameters. Its BatchNorm running statistics can still update. Fine-tuning starts independently and keeps frozen blocks in evaluation mode.

| Stage | Trainable layers | Initial learning rate |
| --- | --- | ---: |
| 1 | Classification head | 0.001 |
| 2 | Head and feature blocks 15 onward | 0.0001 |
| 3 | Head and feature blocks 11 onward | 0.00001 |

Each stage runs up to 10 epochs with early stopping after three consecutive epochs without lower stage validation loss. The scheduler halves the learning rate on a plateau. Each stage restores the lowest-loss checkpoint seen across all stages.

Training writes to `checkpoints/` and leaves the bundled weights intact. To use a custom model in Python, call `load_model("checkpoints/best_plant_doctor.pth")` and pass the result to `predict_image`. Training runs may vary with the hardware, library versions and random initialization.
