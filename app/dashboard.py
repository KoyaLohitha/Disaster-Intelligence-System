
from pathlib import Path

import streamlit as st
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Disaster Intelligence System",
    page_icon="🛰️",
    layout="wide"
)

MODEL_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\disaster_resnet18.pth"
)

API_URL = "http://127.0.0.1:8000/predict"

CLASS_NAMES = [
    "Destroyed",
    "Major_Damage",
    "Minor_Damage",
    "No_Damage"
]

DEVICE = torch.device("cpu")


# ==========================================
# 2. IMAGE TRANSFORMATION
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
# 3. LOAD MODEL FOR GRAD-CAM
# ==========================================

@st.cache_resource
def load_model():

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# 4. GRAD-CAM FUNCTION
# ==========================================

def generate_gradcam(model, input_tensor, class_index):

    activations = []
    gradients = []

    def save_activation(module, inputs, output):
        activations.append(output)

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer = model.layer4[-1]

    forward_handle = target_layer.register_forward_hook(
        save_activation
    )

    backward_handle = target_layer.register_full_backward_hook(
        save_gradient
    )

    try:
        model.zero_grad()

        output = model(input_tensor)

        score = output[0, class_index]
        score.backward()

        activation = activations[0]
        gradient = gradients[0]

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

        cam = cam.squeeze().detach().cpu().numpy()

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        return cam

    finally:
        forward_handle.remove()
        backward_handle.remove()


# ==========================================
# 5. DASHBOARD DESIGN
# ==========================================

st.title("🛰️ Disaster Intelligence System")

st.subheader(
    "AI-Based Satellite Image Building Damage Assessment"
)

st.write(
    "Upload a satellite building image to obtain an "
    "experimental damage classification and Grad-CAM visualization."
)

st.warning(
    "Research prototype only. Predictions are not verified "
    "damage assessments and must not be used for emergency decisions."
)

st.divider()


# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a satellite building image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 7. PREDICTION AND GRAD-CAM
# ==========================================

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        original_image,
        caption="Uploaded satellite image",
        width=450
    )

    if st.button("Analyze Building Image"):

        with st.spinner("Analyzing image using FastAPI..."):

            try:
                # Send image to FastAPI
                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                predicted_class = result["predicted_class"]
                confidence = result["confidence"]
                class_scores = result["class_scores"]

                # Load local model only for Grad-CAM
                if not MODEL_PATH.exists():
                    st.error(
                        f"Model file not found: {MODEL_PATH}"
                    )
                    st.stop()

                model = load_model()

                input_tensor = transform(
                    original_image
                ).unsqueeze(0).to(DEVICE)

                class_index = CLASS_NAMES.index(
                    predicted_class
                )

                heatmap = generate_gradcam(
                    model,
                    input_tensor,
                    class_index
                )

                display_image = original_image.resize(
                    (224, 224)
                )

                display_array = np.array(
                    display_image
                )

                # Prediction results
                st.divider()
                st.subheader("Prediction Results")

                st.metric(
                    "Predicted Damage Category",
                    predicted_class
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.caption(
                    "Confidence is the model's output score, "
                    "not a measure of verified correctness."
                )

                # Class scores
                st.subheader("Class Scores")

                for class_name in CLASS_NAMES:

                    score = class_scores[class_name]

                    st.write(
                        f"{class_name}: {score:.2f}%"
                    )

                    st.progress(
                        float(score / 100)
                    )

                # Grad-CAM visualization
                st.divider()
                st.subheader("Grad-CAM Explainability")

                fig, axes = plt.subplots(
                    1,
                    2,
                    figsize=(11, 5)
                )

                axes[0].imshow(display_array)
                axes[0].set_title("Original Image")
                axes[0].axis("off")

                axes[1].imshow(display_array)
                axes[1].imshow(
                    heatmap,
                    cmap="jet",
                    alpha=0.45
                )

                axes[1].set_title("Grad-CAM Heatmap")
                axes[1].axis("off")

                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                # Save heatmap for download
                fig, ax = plt.subplots(
                    figsize=(6, 6)
                )

                ax.imshow(display_array)
                ax.imshow(
                    heatmap,
                    cmap="jet",
                    alpha=0.45
                )

                ax.axis("off")
                plt.tight_layout()

                heatmap_path = Path(
                    "gradcam_dashboard_result.png"
                )

                fig.savefig(
                    heatmap_path,
                    dpi=150,
                    bbox_inches="tight"
                )

                plt.close(fig)

                st.download_button(
                    "Download Grad-CAM Image",
                    data=heatmap_path.read_bytes(),
                    file_name="gradcam_result.png",
                    mime="image/png"
                )

                st.success(
                    "Analysis completed successfully!"
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please make sure the API server is running."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "The API request timed out. Please try again."
                )

            except requests.exceptions.RequestException as error:
                st.error(
                    f"API request failed: {error}"
                )

            except Exception as error:
                st.error(
                    f"Analysis failed: {error}"
                )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Disaster Intelligence System | Educational Research Prototype"
)
