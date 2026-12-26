# Plant Doctor - Inference Pipeline
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms

# Configuration
MODEL_NAME = "MobileNetV2"
CHECKPOINT_PATH = Path(__file__).resolve().with_name("best_plant_doctor.pth")
IMAGE_SIZE = 224
TOP_K = 3
TEMPERATURE = 1.0
CONFIDENCE_THRESHOLD = 0.70
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image transform
transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# Build model
def build_model(model_name, num_classes):
    if model_name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == "EfficientNetB0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


# Load trained model
def load_model(path=CHECKPOINT_PATH):
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    class_names = checkpoint.get("class_names")
    if (
        not isinstance(class_names, (list, tuple))
        or not class_names
        or not all(isinstance(name, str) and name.strip() for name in class_names)
    ):
        raise ValueError(f"Missing or invalid class_names in {path}")
    model = build_model(MODEL_NAME, len(class_names))
    model.class_names = tuple(class_names)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if state_dict is None:
        raise ValueError(f"Missing model weights in {path}")
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print(f"Loaded {path.name} with {len(class_names)} classes on {DEVICE}")
    return model


# Image validation
def validate_image(image_path):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError("Image file does not exist.")
    if not image_path.is_file():
        raise ValueError("The provided path is not a file.")
    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if image_path.suffix.lower() not in supported_extensions:
        raise ValueError("Unsupported image format.")
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise ValueError("Invalid or corrupted image.")


# Preprocess image
def preprocess_image(image):
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)
    return image_tensor


# Top-k predictions
def predict_image(image_path, model, top_k=TOP_K):
    # Validate image
    image = validate_image(image_path)
    # Preprocess
    image_tensor = preprocess_image(image)
    # Validate top_k
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    top_k = min(top_k, len(model.class_names))
    # Prediction
    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs / TEMPERATURE, dim=1)
        top_probabilities, top_indices = torch.topk(probabilities, k=top_k, dim=1)
    # Convert results
    results = []
    for probability, class_index in zip(top_probabilities[0], top_indices[0]):
        confidence = probability.item()
        class_name = model.class_names[class_index.item()]
        results.append(
            {"class_name": class_name, "confidence": round(confidence * 100, 2)}
        )
    # Best prediction
    best_prediction = results[0]
    if best_prediction["confidence"] / 100 < CONFIDENCE_THRESHOLD:
        status = "Low confidence - Needs review"
    else:
        status = "Prediction available"
    return {
        "image": str(image_path),
        "status": status,
        "predicted_class": best_prediction["class_name"],
        "confidence": best_prediction["confidence"],
        "top_k_predictions": results,
    }


# Main
if __name__ == "__main__":
    model = load_model()
    image_path = input("\nEnter image path: ").strip().strip('"')
    try:
        result = predict_image(image_path=image_path, model=model, top_k=TOP_K)
        print("\n========== PLANT DOCTOR RESULT ==========")
        print("Image:", result["image"])
        print("Status:", result["status"])
        print("Predicted Class:", result["predicted_class"])
        print("Confidence:", f"{result['confidence']}%")
        print("\nTop Predictions:")
        for index, prediction in enumerate(result["top_k_predictions"], start=1):
            print(f"{index}. {prediction['class_name']}: {prediction['confidence']}%")
        print("\n=========================================")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        print("\nError:", error)
