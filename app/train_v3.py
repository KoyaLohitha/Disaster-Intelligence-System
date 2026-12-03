
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

DATA_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2"
)

MODEL_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\models"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "disaster_resnet18_v3.pth"

CHECKPOINT_PATH = MODEL_DIR / "disaster_resnet18_v3_checkpoint.pth"

BATCH_SIZE = 16
EPOCHS = 1
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

print("Device:", DEVICE)
print("Dataset:", DATA_DIR)


# --------------------------------------------------
# 2. IMAGE TRANSFORMS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

train_dir = DATA_DIR / "train"
val_dir = DATA_DIR / "validation"

if not train_dir.exists() or not val_dir.exists():
    raise FileNotFoundError(
        "Training or validation folder was not found. "
        "Check the event_dataset_v2 folder."
    )

train_dataset = datasets.ImageFolder(
    train_dir,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    val_dir,
    transform=val_transform
)

print("\nClass mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings differ.")


# --------------------------------------------------
# 4. DATA LOADERS
# --------------------------------------------------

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


# --------------------------------------------------
# 5. CLASS WEIGHTS
# --------------------------------------------------

class_counts = Counter(train_dataset.targets)

class_weights = []

for class_index in range(len(train_dataset.classes)):
    count = class_counts[class_index]

    class_weights.append(
        len(train_dataset) /
        (len(train_dataset.classes) * count)
    )

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights:", class_weights)


# --------------------------------------------------
# 6. CREATE RESNET18 MODEL
# --------------------------------------------------

print("\nLoading pretrained ResNet18...")

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

input_features = model.fc.in_features
model.fc = nn.Linear(input_features, 4)

model = model.to(DEVICE)


# --------------------------------------------------
# 7. LOSS AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 8. LOAD CHECKPOINT IF AVAILABLE
# --------------------------------------------------

start_epoch = 0
resume_batch = 0

if CHECKPOINT_PATH.exists():

    print("\nExisting checkpoint found.")
    print("Loading previous training progress...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] - 1
    resume_batch = checkpoint["batch"]

    print("Resuming epoch:", start_epoch + 1)
    print("Skipping previously completed batches:", resume_batch)

else:
    print("\nNo checkpoint found. Starting fresh training.")


# --------------------------------------------------
# 9. TRAINING
# --------------------------------------------------

print("\nStarting V3 training...")

for epoch in range(start_epoch, EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        # Skip batches already processed before interruption.
        # The loader shuffles again after restarting, so these
        # are skipped from the new shuffled order.

        if epoch == start_epoch and batch_index < resume_batch:
            continue

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        completed_batch = batch_index + 1

        if completed_batch % 100 == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Batch [{completed_batch}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

        # Save checkpoint every 500 batches

        if completed_batch % 500 == 0:

            torch.save({
                "epoch": epoch + 1,
                "batch": completed_batch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, CHECKPOINT_PATH)

            print(
                f"\nCheckpoint saved at batch {completed_batch}\n"
            )

    # Calculate metrics for the batches processed in this run.

    if total > 0:

        epoch_loss = running_loss / (
            (completed_batch - resume_batch)
        )

        accuracy = 100 * correct / total

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training Loss: {epoch_loss:.4f}")
        print(f"Training Accuracy: {accuracy:.2f}%")

    else:
        print("\nNo new batches were processed.")

    # Save completed model

    torch.save(model.state_dict(), MODEL_PATH)

    print("\nCompleted model saved:", MODEL_PATH)


# --------------------------------------------------
# 10. FINISH
# --------------------------------------------------

print("\nV3 TRAINING COMPLETED!")
