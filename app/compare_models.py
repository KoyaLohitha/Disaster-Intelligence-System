
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from collections import Counter

from model import DisasterDamageModel
from dataset import load_datasets


DEVICE = torch.device("cpu")

MODEL_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\models"
)

ORIGINAL_MODEL = MODEL_DIR / "disaster_resnet18.pth"
IMPROVED_MODEL = MODEL_DIR / "disaster_resnet18_v2.pth"

CLASS_NAMES = [
    "Destroyed",
    "Major_Damage",
    "Minor_Damage",
    "No_Damage"
]


def load_model(model_path):

    model = DisasterDamageModel(num_classes=4).to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()
    return model


def evaluate_predictions(model, loader):

    actual_counts = Counter()
    predicted_counts = Counter()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions.cpu() == labels).sum().item()
            total += labels.size(0)

            actual_counts.update(labels.tolist())
            predicted_counts.update(predictions.cpu().tolist())

    accuracy = 100 * correct / total

    return accuracy, actual_counts, predicted_counts


def main():

    print("Loading validation dataset...")

    _, val_dataset = load_datasets()

    loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    print("Validation images:", len(val_dataset))

    print("\nLoading original model...")
    original = load_model(ORIGINAL_MODEL)

    print("Loading improved model...")
    improved = load_model(IMPROVED_MODEL)

    print("\nEvaluating original model...")
    original_results = evaluate_predictions(original, loader)

    print("Evaluating improved model...")
    improved_results = evaluate_predictions(improved, loader)

    for name, results in [
        ("ORIGINAL MODEL", original_results),
        ("IMPROVED MODEL V2", improved_results)
    ]:

        accuracy, actual, predicted = results

        print("\n==========", name, "==========")
        print(f"Accuracy: {accuracy:.2f}%")

        print("\nActual class counts:")

        for class_id, class_name in enumerate(CLASS_NAMES):
            print(
                class_name,
                ":",
                actual[class_id]
            )

        print("\nPredicted class counts:")

        for class_id, class_name in enumerate(CLASS_NAMES):
            print(
                class_name,
                ":",
                predicted[class_id]
            )


if __name__ == "__main__":
    main()
