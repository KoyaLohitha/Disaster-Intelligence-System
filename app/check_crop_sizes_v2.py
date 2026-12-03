
from pathlib import Path
from PIL import Image
from collections import defaultdict
import statistics

DATA_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops_v2"
)

sizes = defaultdict(list)

print("Checking V2 crop dimensions...")

for class_dir in DATA_DIR.iterdir():

    if not class_dir.is_dir():
        continue

    for image_path in class_dir.glob("*.png"):

        try:
            with Image.open(image_path) as image:
                width, height = image.size
                sizes[class_dir.name].append((width, height))
        except Exception:
            print("Invalid image:", image_path)

print("\n========== V2 CROP SIZE REPORT ==========")

for class_name, dimensions in sorted(sizes.items()):

    widths = [item[0] for item in dimensions]
    heights = [item[1] for item in dimensions]

    areas = [
        width * height
        for width, height in dimensions
    ]

    small = sum(
        1 for width, height in dimensions
        if width < 32 or height < 32
    )

    print(f"\nClass: {class_name}")
    print("Total images:", len(dimensions))
    print("Median width:", statistics.median(widths))
    print("Median height:", statistics.median(heights))
    print("Median area:", statistics.median(areas))
    print("Images smaller than 32x32:", small)

print("\nV2 crop inspection complete!")
