import hashlib
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from dataset_config import DATASET_PATH, IMAGE_EXTENSIONS, class_folders_at

sns.set_style("whitegrid")
random.seed(42)
np.random.seed(42)
data = []
class_folders = class_folders_at(DATASET_PATH)
for folder in class_folders:
    class_name = folder.name
    for image_path in sorted(folder.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            data.append(
                {
                    "class_name": class_name,
                    "image_path": str(image_path),
                    "file_name": image_path.name,
                    "extension": image_path.suffix.lower(),
                }
            )
df = pd.DataFrame(data)
if df.empty:
    raise ValueError("No images found in the dataset!")
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print("Total Images:", len(df))
print("Number of Classes:", df["class_name"].nunique())
print("\nClass Names:")
print(df["class_name"].unique())
print("\nFirst 5 Rows:")
print(df.head())

# Class Distribution
# ------------------------------------------------------------
class_counts = df["class_name"].value_counts()
print("\nClass Distribution:")
print(class_counts)
print("\nAverage Images per Class:", class_counts.mean())
print("\nMinimum Images:", class_counts.min())
print("Maximum Images:", class_counts.max())
# Bar Chart
plt.figure(figsize=(13, 6))
sns.barplot(x=class_counts.index, y=class_counts.values)
plt.title("Number of Images per Class")
plt.xlabel("Plant Disease Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.show()
# Pie Chart
plt.figure(figsize=(9, 9))
plt.pie(
    class_counts.values, labels=class_counts.index, autopct="%1.1f%%", startangle=90
)
plt.title("Class Distribution Percentage")
plt.tight_layout()
plt.show()

# Visualize Sample Images
# ------------------------------------------------------------
NUM_IMAGES = 5
NUM_CLASSES = len(class_folders)
fig, axes = plt.subplots(
    NUM_CLASSES, NUM_IMAGES, figsize=(15, 3 * NUM_CLASSES), squeeze=False
)
for i, folder in enumerate(class_folders):
    image_paths = df[df["class_name"] == folder.name]["image_path"].tolist()
    selected_images = random.sample(image_paths, min(NUM_IMAGES, len(image_paths)))
    for j in range(NUM_IMAGES):
        ax = axes[i, j]
        ax.axis("off")
        if j < len(selected_images):
            image = Image.open(selected_images[j]).convert("RGB")
            ax.imshow(image)
            if j == 0:
                ax.set_ylabel(folder.name, fontsize=9)
plt.suptitle("Sample Images from Each Class", fontsize=16)
plt.tight_layout()
plt.show()

# Check Image Integrity and Extract Metadata
# ------------------------------------------------------------
image_metadata = []
corrupted_images = []
for row in df.itertuples(index=False):
    try:
        with Image.open(row.image_path) as image:
            image.verify()
        with Image.open(row.image_path) as image:
            width, height = image.size
            image_mode = image.mode
            rgb_image = image.convert("RGB")
            rgb_image.thumbnail((256, 256))
            image_array = np.array(rgb_image, dtype=np.float32)
            rgb_mean = image_array.mean(axis=(0, 1))
        image_metadata.append(
            {
                "class_name": row.class_name,
                "image_path": row.image_path,
                "width": width,
                "height": height,
                "resolution": width * height,
                "aspect_ratio": width / height,
                "image_mode": image_mode,
                "red_mean": rgb_mean[0],
                "green_mean": rgb_mean[1],
                "blue_mean": rgb_mean[2],
            }
        )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        corrupted_images.append(
            {
                "image_path": row.image_path,
                "class_name": row.class_name,
                "error": str(error),
            }
        )
metadata_df = pd.DataFrame(image_metadata)
corrupted_df = pd.DataFrame(corrupted_images)
print("\nImage Integrity Report")
print("-" * 40)
print("Valid Images:", len(metadata_df))
print("Corrupted Images:", len(corrupted_df))
if not corrupted_df.empty:
    print("\nCorrupted Image Details:")
    print(corrupted_df.head(20))

# Image Dimensions Analysis
# ------------------------------------------------------------
print("\nImage Dimensions Statistics:")
print(metadata_df[["width", "height", "resolution"]].describe())
# Width Distribution
plt.figure(figsize=(8, 5))
sns.histplot(metadata_df["width"], bins=30, kde=True)
plt.title("Image Width Distribution")
plt.xlabel("Width (Pixels)")
plt.ylabel("Frequency")
plt.show()
# Height Distribution
plt.figure(figsize=(8, 5))
sns.histplot(metadata_df["height"], bins=30, kde=True)
plt.title("Image Height Distribution")
plt.xlabel("Height (Pixels)")
plt.ylabel("Frequency")
plt.show()
# Resolution Distribution
plt.figure(figsize=(8, 5))
sns.histplot(metadata_df["resolution"], bins=30, kde=True)
plt.title("Image Resolution Distribution")
plt.xlabel("Total Pixels")
plt.ylabel("Frequency")
plt.show()

# Aspect Ratio Analysis
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(metadata_df["aspect_ratio"], bins=30, kde=True)
plt.axvline(x=1, color="red", linestyle="--", label="Square Image (1:1)")
plt.title("Image Aspect Ratio Distribution")
plt.xlabel("Width / Height")
plt.legend()
plt.show()

# RGB Color Analysis
# ------------------------------------------------------------
rgb_columns = ["red_mean", "green_mean", "blue_mean"]
plt.figure(figsize=(10, 5))
for column in rgb_columns:
    sns.kdeplot(metadata_df[column], label=column, fill=False)
plt.title("RGB Color Distribution")
plt.xlabel("Mean Pixel Intensity")
plt.legend()
plt.show()
# Average RGB Values per Class
rgb_by_class = metadata_df.groupby("class_name")[rgb_columns].mean()
print("\nAverage RGB Values per Class:")
print(rgb_by_class)
rgb_by_class.plot(kind="bar", figsize=(13, 6))
plt.title("Average RGB Values per Class")
plt.xlabel("Class")
plt.ylabel("Mean Pixel Intensity")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.show()

# Detect Exact Duplicate Images
# ------------------------------------------------------------
hash_dict = defaultdict(list)
for image_path in df["image_path"]:
    sha256 = hashlib.sha256()
    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    image_hash = sha256.hexdigest()
    hash_dict[image_hash].append(image_path)
duplicate_groups = {
    image_hash: paths for image_hash, paths in hash_dict.items() if len(paths) > 1
}
print("\nDuplicate Image Analysis")
print("-" * 40)
print("Number of Duplicate Groups:", len(duplicate_groups))
for image_hash, paths in list(duplicate_groups.items())[:10]:
    print("\nDuplicate Group:")
    for path in paths:
        print(path)

# Image Format Analysis
# ------------------------------------------------------------
print("\nImage Extensions Distribution:")
print(df["extension"].value_counts())
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="extension", order=df["extension"].value_counts().index)
plt.title("Image File Extensions")
plt.xlabel("Extension")
plt.ylabel("Number of Images")
plt.show()

# Image Color Mode Analysis
# ------------------------------------------------------------
print("\nImage Color Modes:")
print(metadata_df["image_mode"].value_counts())
plt.figure(figsize=(8, 5))
sns.countplot(data=metadata_df, x="image_mode")
plt.title("Image Color Modes Distribution")
plt.xlabel("Color Mode")
plt.ylabel("Number of Images")
plt.show()

# Final EDA Summary
# ------------------------------------------------------------
print("\n")
print("=" * 60)
print("PLANT DOCTOR - FINAL EDA SUMMARY")
print("=" * 60)
print("Total Images:", len(df))
print("Total Classes:", df["class_name"].nunique())
print("Valid Images:", len(metadata_df))
print("Corrupted Images:", len(corrupted_df))
print("Duplicate Groups:", len(duplicate_groups))
print("Average Images per Class:", round(class_counts.mean(), 2))
print("Class Imbalance Ratio:", round(class_counts.max() / class_counts.min(), 2))
print(
    "Unique Image Dimensions:",
    metadata_df[["width", "height"]].drop_duplicates().shape[0],
)

# Save EDA Reports
# ------------------------------------------------------------
OUTPUT_DIR = Path("output/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
class_counts.to_csv(OUTPUT_DIR / "class_distribution.csv")
metadata_df.to_csv(OUTPUT_DIR / "image_metadata.csv", index=False)
corrupted_df.to_csv(OUTPUT_DIR / "corrupted_images.csv", index=False)
print("\nEDA Reports Saved Successfully!")
print("Output Folder:", OUTPUT_DIR)
# END OF PLANT DOCTOR EDA
