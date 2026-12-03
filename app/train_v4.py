
from pathlib import Path
import random
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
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

MODEL_PATH = MODEL_DIR / "disaster_mobilenet_v3_v4.pth"
CHECKPOINT_PATH = MODEL_DIR / "disaster_mobilenet_v3_v4_checkpoint.pth"

BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 0.001
SAMPLES_PER_CLASS = 2000
CHECKPOINT_EVERY = 100

RANDOM_SEED = 42
DEVICE = torch.device("cpu")

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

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
    raise FileNotFoundError("Dataset folders not found.")

full_train_dataset = datasets.ImageFolder(
    train_dir,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    val_dir,
    transform=val_transform
)

print("\nClass mapping:", full_train_dataset.class_to_idx)
print("Full training images:", len(full_train_dataset))
print("Validation images:", len(val_dataset))

if full_train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Class mappings do not match.")

if len(full_train_dataset.classes) != 4:
    raise ValueError("Expected four damage classes.")


# --------------------------------------------------
# 4. CREATE BALANCED TRAINING SAMPLE
# --------------------------------------------------

class_indices = {i: [] for i in range(4)}

for index, label in enumerate(full_train_dataset.targets):
    class_indices[label].append(index)

selected_indices = []

for class_index in range(4):
    available = class_indices[class_index]

    if len(available) < SAMPLES_PER_CLASS:
        raise ValueError(
            f"Not enough images for class {class_index}"
        )

    selected = random.sample(
        available,
        SAMPLES_PER_CLASS
    )

    selected_indices.extend(selected)

random.shuffle(selected_indices)

train_dataset = Subset(
    full_train_dataset,
    selected_indices
)

print("\nBalanced training sample:", len(train_dataset))

for class_index in range(4):
    print(
        full_train_dataset.classes[class_index],
        ":",
        SAMPLES_PER_CLASS
    )


# --------------------------------------------------
# 5. DATA LOADER
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# --------------------------------------------------
# 6. CREATE MOBILENETV3-SMALL
# --------------------------------------------------

print("\nLoading MobileNetV3-Small...")

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    4
)

model = model.to(DEVICE)


# --------------------------------------------------
# 7. LOSS AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 8. RESUME CHECKPOINT
# --------------------------------------------------

start_epoch = 0
resume_batch = 0

if CHECKPOINT_PATH.exists():

    print("\nCheckpoint found. Loading progress...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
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
    print("Previous batch:", resume_batch)

else:
    print("\nNo checkpoint found. Starting fresh.")


# --------------------------------------------------
# 9. TRAINING
# --------------------------------------------------

print("\nStarting MobileNetV3 training...")

for epoch in range(start_epoch, EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    epoch_resume_batch = (
        resume_batch if epoch == start_epoch else 0
    )

    for batch_index, (images, labels) in enumerate(train_loader):

        if batch_index < epoch_resume_batch:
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

        if completed_batch % 25 == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Batch [{completed_batch}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

        # Save checkpoint regularly

        if completed_batch % CHECKPOINT_EVERY == 0:

            torch.save({
                "epoch": epoch + 1,
                "batch": completed_batch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }, CHECKPOINT_PATH)

            print(
                "\nCheckpoint saved at batch",
                completed_batch
            )

    # Epoch summary

    if total > 0:

        average_loss = running_loss / (
            len(train_loader) - epoch_resume_batch
        )

        accuracy = 100 * correct / total

        print("\nEpoch:", epoch + 1)
        print("Training loss:", round(average_loss, 4))
        print("Training accuracy:", round(accuracy, 2), "%")

    # Save completed epoch model

    torch.save(model.state_dict(), MODEL_PATH)

    print("Model saved:", MODEL_PATH)

    # Next epoch starts from the beginning

    resume_batch = 0


# --------------------------------------------------
# 10. FINISH
# --------------------------------------------------

print("\nMOBILENETV3 TRAINING COMPLETED!")
