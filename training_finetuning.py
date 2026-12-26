from pathlib import Path

import torch
from torch import nn, optim
from torchvision import models

from data_pipeline import class_names, train_loader, val_loader

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = len(class_names)
EPOCHS = 10
PATIENCE = 3
CHECKPOINT_PATH = Path("checkpoints/best_plant_doctor.pth")
CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
print("Device:", DEVICE)
print("Classes:", NUM_CLASSES)

# Load Pretrained MobileNetV2
weights = models.MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights)
# Replace Classification Head
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
model = model.to(DEVICE)
print("\nMobileNetV2 Loaded Successfully!")

# Define Loss Function
criterion = nn.CrossEntropyLoss()


# Function to Freeze / Unfreeze Layers
def configure_trainable_layers(model, unfreeze_from=None):
    # Freeze entire Backbone
    for param in model.features.parameters():
        param.requires_grad = False
    # Unfreeze selected Backbone Layers
    if unfreeze_from is not None:
        for idx in range(unfreeze_from, len(model.features)):
            for param in model.features[idx].parameters():
                param.requires_grad = True
    # Classification Head is always trainable
    for param in model.classifier.parameters():
        param.requires_grad = True


# Function to Set Training Mode
def set_training_mode(model, unfreeze_from=None):
    model.train()
    # Keep the entire backbone in evaluation mode first.
    # This prevents frozen BatchNorm statistics from changing.
    model.features.eval()
    # Enable training mode only for unfrozen blocks
    if unfreeze_from is not None:
        for idx in range(unfreeze_from, len(model.features)):
            model.features[idx].train()
    model.classifier.train()


# Training Function
def train_one_epoch(model, loader, optimizer, unfreeze_from):
    set_training_mode(model, unfreeze_from)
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
        # Statistics
        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    epoch_loss = running_loss / total
    epoch_accuracy = correct / total
    return epoch_loss, epoch_accuracy


# Validation Function
def validate(model, loader):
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


# Training Stage Function
def train_stage(model, stage_name, unfreeze_from, learning_rate, epochs=EPOCHS):
    global_best_loss = train_stage.best_loss
    print("\n" + "=" * 50)
    print("Starting:", stage_name)
    print("=" * 50)
    # Configure Trainable Layers
    configure_trainable_layers(model, unfreeze_from)
    # Show Trainable Parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable Parameters:", trainable_params)
    # Optimizer
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate
    )
    # Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-7
    )
    # Early Stopping Variables
    best_stage_loss = float("inf")
    early_stop_counter = 0
    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, unfreeze_from
        )
        val_loss, val_accuracy = validate(model, val_loader)
        # Update Learning Rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy * 100:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
        print(f"Learning Rate: {current_lr:.7f}")
        # Checkpointing
        if val_loss < global_best_loss:
            global_best_loss = val_loss
            train_stage.best_loss = global_best_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "best_val_loss": global_best_loss,
                    "stage": stage_name,
                    "epoch": epoch + 1,
                },
                CHECKPOINT_PATH,
            )
            print("Best Checkpoint Saved!")
        # Early Stopping
        if val_loss < best_stage_loss:
            best_stage_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
        if early_stop_counter >= PATIENCE:
            print("\nEarly Stopping Triggered!")
            break
    train_stage.best_loss = global_best_loss
    # Restore globally best model before next stage
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("\nStage Completed:", stage_name)
    return model


train_stage.best_loss = float("inf")

# Stage 1: Train Classification Head
model = train_stage(
    model=model,
    stage_name="Stage 1 - Classification Head",
    unfreeze_from=None,
    learning_rate=0.001,
    epochs=10,
)

# Stage 2: Unfreeze Last 4 Blocks
model = train_stage(
    model=model,
    stage_name="Stage 2 - Partial Fine Tuning",
    unfreeze_from=15,
    learning_rate=0.0001,
    epochs=10,
)

# Stage 3: Unfreeze More Backbone Layers
model = train_stage(
    model=model,
    stage_name="Stage 3 - Deeper Fine Tuning",
    unfreeze_from=11,
    learning_rate=0.00001,
    epochs=10,
)

# Final Evaluation on Validation Set
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
val_loss, val_accuracy = validate(model, val_loader)
print("\n" + "=" * 50)
print("FINAL TRAINING RESULTS")
print("=" * 50)
print(f"Best Validation Loss: {val_loss:.4f}")
print(f"Best Validation Accuracy: {val_accuracy * 100:.2f}%")
print("Best Stage:", checkpoint["stage"])
print("Best Epoch:", checkpoint["epoch"])
print("\nModel Saved At:", CHECKPOINT_PATH)
print("\nTraining and Fine-Tuning Completed!")
