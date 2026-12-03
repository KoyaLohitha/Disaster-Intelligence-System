
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
from torchvision import models, transforms


# ==========================================
# 1. PROJECT PATHS
# ==========================================

MODEL_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\disaster_resnet18.pth"
)

IMAGE_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2\validation\Major_Damage"
)

OUTPUT_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\gradcam_result.png"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Destroyed",
    "Major_Damage",
    "Minor_Damage",
    "No_Damage"
]


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. LOAD RESNET18 MODEL
# ==========================================

print("Loading ResNet18 model...")

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    4
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Remove wrapper prefix from saved parameter names
state_dict = {
    key.removeprefix("model."): value
    for key, value in state_dict.items()
}

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. SELECT VALIDATION IMAGE
# ==========================================

print("Selecting validation image...")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_DIR}"
    )

image_files = []

for extension in ["*.png", "*.jpg", "*.jpeg"]:
    image_files.extend(IMAGE_DIR.glob(extension))

if not image_files:
    raise FileNotFoundError(
        f"No images found in: {IMAGE_DIR}"
    )

selected_image = sorted(image_files)[0]

original_image = Image.open(
    selected_image
).convert("RGB")

input_tensor = transform(
    original_image
).unsqueeze(0).to(DEVICE)

print("Selected image:", selected_image.name)


# ==========================================
# 5. REGISTER GRAD-CAM HOOKS
# ==========================================

activations = []
gradients = []


def save_activation(module, inputs, output):
    activations.append(output)


def save_gradient(module, grad_input, grad_output):
    gradients.append(grad_output[0])


target_layer = model.layer4[-1]

target_layer.register_forward_hook(
    save_activation
)

target_layer.register_full_backward_hook(
    save_gradient
)


# ==========================================
# 6. FORWARD AND BACKWARD PASS
# ==========================================

print("Generating Grad-CAM...")

model.zero_grad()

output = model(input_tensor)

predicted_index = output.argmax(dim=1).item()

predicted_class = CLASS_NAMES[predicted_index]

score = output[0, predicted_index]

score.backward()

activation = activations[0]
gradient = gradients[0]


# ==========================================
# 7. GENERATE HEATMAP
# ==========================================

weights = gradient.mean(
    dim=(2, 3),
    keepdim=True
)

cam = (weights * activation).sum(
    dim=1,
    keepdim=True
)

cam = F.relu(cam)

cam = F.interpolate(
    cam,
    size=(224, 224),
    mode="bilinear",
    align_corners=False
)

cam = cam.squeeze().detach().numpy()

cam = (
    cam - cam.min()
) / (
    cam.max() - cam.min() + 1e-8
)


# ==========================================
# 8. DISPLAY AND SAVE RESULT
# ==========================================

display_image = original_image.resize(
    (224, 224)
)

display_image = np.array(display_image)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.imshow(display_image)

plt.title("Original Building Image")

plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(display_image)

plt.imshow(
    cam,
    cmap="jet",
    alpha=0.45
)

plt.title(
    f"Grad-CAM Prediction: {predicted_class}"
)

plt.axis("off")

plt.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 9. FINAL OUTPUT
# ==========================================

print("\nGRAD-CAM COMPLETED!")
print("Predicted class:", predicted_class)
print("Input image:", selected_image)
print("Heatmap saved at:", OUTPUT_PATH)
