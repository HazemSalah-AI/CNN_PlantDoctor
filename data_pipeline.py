import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataset_config import DATASET_PATH, IMAGE_EXTENSIONS, class_folders_at

# Configuration
IMAGE_SIZE = 224
BATCH_SIZE = 32
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
NUM_WORKERS = 0
# Reproducibility
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

# Collect Dataset Information
data = []
class_folders = class_folders_at(DATASET_PATH)
class_names = [folder.name for folder in class_folders]
class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
for folder in class_folders:
    class_name = folder.name
    for image_path in sorted(folder.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            data.append(
                {
                    "image_path": str(image_path),
                    "class_name": class_name,
                    "label": class_to_idx[class_name],
                }
            )
if not data:
    raise ValueError("No supported images in the dataset.")
df = pd.DataFrame(data)
print("Total Images:", len(df))
print("Number of Classes:", len(class_names))
print("\nClass Distribution:")
print(df["class_name"].value_counts())

# Train / Validation / Test Split
# First: Split Train and Temporary Data
train_df, temp_df = train_test_split(
    df,
    test_size=(VAL_RATIO + TEST_RATIO),
    random_state=RANDOM_STATE,
    stratify=df["label"],
)
# Second: Split Temporary Data into Validation and Test
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"]
)
# Reset indexes
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Check for overlapping paths. Content duplicates are audited separately.
train_paths = set(train_df["image_path"])
val_paths = set(val_df["image_path"])
test_paths = set(test_df["image_path"])
assert train_paths.isdisjoint(val_paths)
assert train_paths.isdisjoint(test_paths)
assert val_paths.isdisjoint(test_paths)
print("\nNo overlapping image paths detected!")
print("\nDataset Split:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# Define Transforms
# Training Transform with Data Augmentation
train_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
# Validation and Test Transform
# No Data Augmentation
val_test_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# Create Custom Dataset Class
class PlantDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        image_path = self.dataframe.iloc[idx]["image_path"]
        label = int(self.dataframe.iloc[idx]["label"])
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# Create Dataset Objects
train_dataset = PlantDataset(dataframe=train_df, transform=train_transform)
val_dataset = PlantDataset(dataframe=val_df, transform=val_test_transform)
test_dataset = PlantDataset(dataframe=test_df, transform=val_test_transform)

# Create DataLoaders
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

# Verify Data Pipeline
if __name__ == "__main__":
    images, labels = next(iter(train_loader))
    print("\nData Pipeline Verification:")
    print("Images Shape:", images.shape)
    print("Labels Shape:", labels.shape)
    print("Number of Train Batches:", len(train_loader))
    print("Number of Validation Batches:", len(val_loader))
    print("Number of Test Batches:", len(test_loader))
    print("\nClass Mapping:")
    print(class_to_idx)
    print("\nData Pipeline Completed Successfully!")
