
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

SOURCE_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops"
)

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\dataset"
)

CLASSES = [
    "No_Damage",
    "Minor_Damage",
    "Major_Damage",
    "Destroyed"
]

random.seed(42)

def main():
    groups = defaultdict(list)

    print("Collecting building images...")

    for class_name in CLASSES:
        folder = SOURCE_DIR / class_name

        for image_path in folder.glob("*.png"):
            # Remove the final building index to identify
            # the original satellite image.
            group_name = image_path.stem.rsplit("_", 1)[0]
            groups[group_name].append((image_path, class_name))

    group_names = sorted(groups)
    random.shuffle(group_names)

    split_index = int(len(group_names) * 0.8)
    train_groups = set(group_names[:split_index])

    counts = {
        "train": defaultdict(int),
        "validation": defaultdict(int)
    }

    print("Copying images into dataset folders...")

    for group_name, images in groups.items():
        split = "train" if group_name in train_groups else "validation"

        for source_path, class_name in images:
            destination = OUTPUT_DIR / split / class_name
            destination.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source_path, destination / source_path.name)
            counts[split][class_name] += 1

    print("\nDataset split complete!")

    for split in ["train", "validation"]:
        print(f"\n{split.upper()}:")
        for class_name in CLASSES:
            print(f"{class_name}: {counts[split][class_name]}")
        print("Total:", sum(counts[split].values()))

    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
