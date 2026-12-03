
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2")

# Image preprocessing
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

validation_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_datasets():
    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform
    )

    validation_dataset = datasets.ImageFolder(
        DATA_DIR / "validation",
        transform=validation_transform
    )

    return train_dataset, validation_dataset


if __name__ == "__main__":
    train_dataset, validation_dataset = load_datasets()

    print("Datasets loaded successfully!")

    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))

    print("Class names:", train_dataset.classes)
    print("Class mapping:", train_dataset.class_to_idx)

    image, label = train_dataset[0]

    print("Sample image shape:", image.shape)
    print("Sample label:", label)
