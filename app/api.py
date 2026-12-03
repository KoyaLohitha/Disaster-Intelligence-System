from pathlib import Path
from io import BytesIO

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException


app = FastAPI(
    title="Disaster Intelligence System API",
    description="Experimental building damage classification API",
    version="1.0.0"
)

MODEL_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\disaster_resnet18.pth"
)

CLASS_NAMES = [
    "No_Damage",
    "Minor_Damage",
    "Major_Damage",
    "Destroyed"
]

device = torch.device("cpu")

model = models.resnet18(weights=None)
input_features = model.fc.in_features
model.fc = nn.Linear(input_features, len(CLASS_NAMES))

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

state_dict = {
    key.removeprefix("model."): value
    for key, value in state_dict.items()
}

model.load_state_dict(state_dict)
model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.get("/")
def home():
    return {
        "message": "Disaster Intelligence System API is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model": "ResNet18"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    contents = await file.read()

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    scores = {
        name: round(float(probabilities[i]) * 100, 2)
        for i, name in enumerate(CLASS_NAMES)
    }

    predicted_index = int(torch.argmax(probabilities).item())

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index]) * 100, 2
        ),
        "class_scores": scores
    }