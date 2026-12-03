
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import Counter
from pathlib import Path

from model import DisasterDamageModel
from dataset import load_datasets

# Configuration
BATCH_SIZE = 16
EPOCHS = 1
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\models"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading datasets...")

    train_dataset, val_dataset = load_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    # Calculate class weights
    class_counts = Counter(train_dataset.targets)

    weights = [
        len(train_dataset) / (4 * class_counts[i])
        for i in range(4)
    ]

    class_weights = torch.tensor(
        weights, dtype=torch.float32
    ).to(DEVICE)

    print("Class weights:", class_weights.tolist())

    # Create model
    model = DisasterDamageModel(num_classes=4).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training
    print("\nStarting training...")

    model.train()

    for epoch in range(EPOCHS):
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Batch {batch_index + 1}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        accuracy = 100 * correct / total

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {running_loss / len(train_loader):.4f} "
            f"| Training accuracy: {accuracy:.2f}%"
        )

    # Save model
    model_path = OUTPUT_DIR / "disaster_resnet18.pth"

    torch.save(model.state_dict(), model_path)

    print("\nTraining test completed!")
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()
