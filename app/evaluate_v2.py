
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

MODEL_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\disaster_resnet18_v2.pth"
)

OUTPUT_PATH = Path(
    r"D:\Disaster-Intelligence-Data\processed\models\evaluation_report_v2.txt"
)


def main():

    print("Loading validation dataset...")

    _, val_dataset = load_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    print("Validation images:", len(val_dataset))

    print("\nLoading improved model...")

    model = DisasterDamageModel(num_classes=4).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    all_labels = []
    all_predictions = []

    print("\nEvaluating model...")

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(val_loader):

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Processed batch "
                    f"{batch_index + 1}/{len(val_loader)}"
                )

    class_names = [
        "Destroyed",
        "Major_Damage",
        "Minor_Damage",
        "No_Damage"
    ]

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        target_names=class_names,
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3]
    )

    print("\n========== EVALUATION RESULTS ==========")

    print(f"Validation accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        file.write(
            f"Validation accuracy: {accuracy * 100:.2f}%\n\n"
        )

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print("\nEvaluation report saved at:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
