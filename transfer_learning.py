from pathlib import Path

import torch
from torch import nn, optim
from torchvision import models

from data_pipeline import class_names, train_loader, val_loader

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = len(class_names)
LEARNING_RATE = 0.001
EPOCHS = 10
print("Device:", DEVICE)
print("Number of Classes:", NUM_CLASSES)

# Load Pretrained MobileNetV2
# Load MobileNetV2 with ImageNet pretrained weights
weights = models.MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights)
print("\nMobileNetV2 Loaded Successfully!")

# Freeze Backbone
# Freeze all backbone parameters
for param in model.features.parameters():
    param.requires_grad = False
print("Backbone Frozen Successfully!")

# Replace Classification Head
# Get the number of input features
in_features = model.classifier[1].in_features
# Replace the final classification layer
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
print("\nNew Classification Head:")
print(model.classifier)

# Move Model to Device
model = model.to(DEVICE)

# Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
# Train only the classification head
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)

# Verify Frozen Parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print("\nModel Parameters:")
print("Trainable Parameters:", trainable_params)
print("Frozen Parameters:", frozen_params)


# Training Function
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        # Forward Pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward Pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Calculate Loss
        running_loss += loss.item() * images.size(0)
        # Calculate Accuracy
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    epoch_loss = running_loss / total
    epoch_accuracy = correct / total
    return epoch_loss, epoch_accuracy


# Validation Function
def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    val_loss = running_loss / total
    val_accuracy = correct / total
    return val_loss, val_accuracy


# Training Loop
for epoch in range(EPOCHS):
    train_loss, train_accuracy = train_one_epoch(
        model, train_loader, criterion, optimizer
    )
    val_loss, val_accuracy = validate(model, val_loader, criterion)
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

# Save Model
Path("checkpoints").mkdir(exist_ok=True)
torch.save(
    {"model_state_dict": model.state_dict(), "class_names": class_names},
    "checkpoints/mobilenetv2_plant_doctor.pth",
)
print("\nModel Saved Successfully!")
print("Transfer Learning Completed!")
