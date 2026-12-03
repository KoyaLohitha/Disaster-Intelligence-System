
from pathlib import Path
from PIL import Image

CROP_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops"
)

classes = [
    "No_Damage",
    "Minor_Damage",
    "Major_Damage",
    "Destroyed"
]

print("Checking building crop dataset...\n")

total = 0

for class_name in classes:
    folder = CROP_DIR / class_name
    image_files = list(folder.glob("*.png"))

    valid = 0

    for image_path in image_files:
        try:
            with Image.open(image_path) as image:
                image.verify()
            valid += 1
        except Exception:
            print("Invalid image:", image_path.name)

    print(f"{class_name}: {valid} valid images")
    total += valid

print("\nTotal valid images:", total)
print("Dataset check complete!")
