
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import DisasterDamageModel
from dataset import load_datasets

DEVICE = torch.device("cpu")
BATCH_SIZE = 32

MODEL_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\disaster_resnet18.pth"
)

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\models"
)


def main():
    print("Loading validation dataset...")

    train_dataset, val_dataset = load_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    class_names = val_dataset.classes

    print("Validation images:", len(val_dataset))
    print("Classes:", class_names)

    print("\nLoading trained model...")

    model = DisasterDamageModel(num_classes=4).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    actual_labels = []
    predicted_labels = []

    print("\nStarting evaluation...")

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(val_loader):
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual_labels.extend(labels.numpy())
            predicted_labels.extend(predictions.cpu().numpy())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Batch {batch_index + 1}/{len(val_loader)} completed"
                )

    accuracy = accuracy_score(actual_labels, predicted_labels)

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Validation Accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3],
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3]
    )

    print("\nConfusion Matrix:")
    print(matrix)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "evaluation_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("DISASTER INTELLIGENCE SYSTEM\n")
        file.write("MODEL EVALUATION RESULTS\n\n")
        file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print("\nEvaluation completed!")
    print("Report saved at:", report_path)


if __name__ == "__main__":
    main()
