
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2")
MODEL_PATH = Path(r"D:\Disaster-Intelligence-Data\processed\models\disaster_mobilenet_v3_v4.pth")
REPORT_PATH = Path(r"D:\Disaster-Intelligence-Data\processed\models\evaluation_report_v4.txt")

BATCH_SIZE = 16
DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_dataset = datasets.ImageFolder(DATA_DIR / "validation", transform=transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = models.mobilenet_v3_small(
    weights=None
)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 4)

state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

all_labels = []
all_predictions = []

print("Starting V4 evaluation...")
with torch.no_grad():
    for batch_index, (images, labels) in enumerate(val_loader, start=1):
        images = images.to(DEVICE)
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.numpy())

        if batch_index % 50 == 0:
            print(f"Processed batch {batch_index}/{len(val_loader)}")

class_names = val_dataset.classes
accuracy = accuracy_score(all_labels, all_predictions)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    digits=4,
    zero_division=0
)

matrix = confusion_matrix(all_labels, all_predictions)

results = (
    "MOBILENETV3 V4 EVALUATION\n"
    f"Validation images: {len(val_dataset)}\n"
    f"Accuracy: {accuracy * 100:.2f}%\n\n"
    "CLASSIFICATION REPORT\n"
    f"{report}\n"
    "CONFUSION MATRIX\n"
    f"{matrix}\n"
)

print(results)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(results, encoding="utf-8")

print(f"Report saved to: {REPORT_PATH}")
