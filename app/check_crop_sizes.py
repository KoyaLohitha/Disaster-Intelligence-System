
from pathlib import Path
from PIL import Image
from collections import defaultdict
import statistics

DATA_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset"
)

sizes = defaultdict(list)

print("Checking crop dimensions...")

for split_dir in DATA_DIR.iterdir():

    if not split_dir.is_dir():
        continue

    print("Checking folder:", split_dir.name)

    for class_dir in split_dir.iterdir():

        if not class_dir.is_dir():
            continue

        for image_path in class_dir.glob("*.png"):
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    sizes[class_dir.name].append((width, height))
            except Exception:
                print("Unreadable image:", image_path)

print("\n========== CROP SIZE REPORT ==========")

for class_name, dimensions in sorted(sizes.items()):

    widths = [w for w, h in dimensions]
    heights = [h for w, h in dimensions]
    areas = [w * h for w, h in dimensions]

    small_count = sum(
        w < 32 or h < 32 for w, h in dimensions
    )

    print(f"\nClass: {class_name}")
    print("Total images:", len(dimensions))
    print("Median width:", statistics.median(widths))
    print("Median height:", statistics.median(heights))
    print("Median area:", statistics.median(areas))
    print("Images smaller than 32x32:", small_count)

print("\nCrop inspection complete!")
