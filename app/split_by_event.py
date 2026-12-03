
import random
import shutil
from pathlib import Path
from collections import defaultdict

SOURCE_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops"
)

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset"
)

CLASSES = [
    "No_Damage",
    "Minor_Damage",
    "Major_Damage",
    "Destroyed"
]

random.seed(42)

def main():
    events = defaultdict(list)

    print("Collecting images by disaster event...")

    for class_name in CLASSES:
        for image_path in (SOURCE_DIR / class_name).glob("*.png"):
            filename = image_path.stem
            event_name = filename.split("_")[0]
            events[event_name].append((image_path, class_name))

    event_names = sorted(events)
    random.shuffle(event_names)

    split_index = int(len(event_names) * 0.8)
    train_events = set(event_names[:split_index])

    print("Training events:", sorted(train_events))
    print("Validation events:", sorted(set(event_names) - train_events))

    counts = {
        "train": defaultdict(int),
        "validation": defaultdict(int)
    }

    print("\nCopying images...")

    for event_name, images in events.items():
        split = "train" if event_name in train_events else "validation"

        for source_path, class_name in images:
            destination = OUTPUT_DIR / split / class_name
            destination.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source_path, destination / source_path.name)
            counts[split][class_name] += 1

    print("\nCorrected dataset created!")

    for split in ["train", "validation"]:
        print(f"\n{split.upper()}:")
        for class_name in CLASSES:
            print(f"{class_name}: {counts[split][class_name]}")
        print("Total:", sum(counts[split].values()))

    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
