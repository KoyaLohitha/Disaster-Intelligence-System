
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import random

from model import DisasterDamageModel
from dataset import load_datasets


# ---------------- CONFIGURATION ----------------

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 0.0005
SAMPLES_PER_CLASS = 2000
SEED = 42

DEVICE = torch.device("cpu")

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "disaster_resnet18_v2.pth"


# ---------------- BALANCED DATASET ----------------

def make_balanced_subset(dataset):

    random.seed(SEED)

    class_indices = {
        class_id: []
        for class_id in range(4)
    }

    for index, label in enumerate(dataset.targets):
        class_indices[label].append(index)

    selected_indices = []

    print("\nSelecting balanced training images...")

    for class_id in range(4):

        indices = class_indices[class_id]
        random.shuffle(indices)

        selected = indices[:SAMPLES_PER_CLASS]

        selected_indices.extend(selected)

        print(
            f"Class {class_id}: "
            f"{len(selected)} images selected"
        )

    random.shuffle(selected_indices)

    return Subset(dataset, selected_indices)


# ---------------- MAIN TRAINING ----------------

def main():

    print("Loading datasets...")

    train_dataset, val_dataset = load_datasets()

    small_train_dataset = make_balanced_subset(
        train_dataset
    )

    train_loader = DataLoader(
        small_train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    print("\nTraining images:", len(small_train_dataset))
    print("Validation images:", len(val_dataset))

    # Create model
    print("\nCreating ResNet18 model...")

    model = DisasterDamageModel(
        num_classes=4
    ).to(DEVICE)

    # Freeze all model parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze only the final classification layer
    for parameter in model.model.fc.parameters():
        parameter.requires_grad = True

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.model.fc.parameters(),
        lr=LEARNING_RATE
    )

    # Training
    print("\nStarting improved training...")

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (images, labels) in enumerate(
            train_loader
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"| Batch {batch_index + 1}/"
                    f"{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        accuracy = 100 * correct / total

        average_loss = (
            running_loss / len(train_loader)
        )

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
            f" | Loss: {average_loss:.4f}"
            f" | Training accuracy: {accuracy:.2f}%"
        )

        # Save checkpoint
        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Model checkpoint saved:", MODEL_PATH)

    print("\nImproved training completed!")


if __name__ == "__main__":
    main()
