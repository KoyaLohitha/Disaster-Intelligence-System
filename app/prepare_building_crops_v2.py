
import json
from pathlib import Path
from collections import Counter

from PIL import Image
from shapely import wkt

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\raw\xbd\train")
IMAGE_DIR = DATA_DIR / "labels" / "images"
LABEL_DIR = DATA_DIR / "labels"

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops_v2"
)

CLASS_NAMES = {
    "no-damage": "No_Damage",
    "minor-damage": "Minor_Damage",
    "major-damage": "Major_Damage",
    "destroyed": "Destroyed",
}

MARGIN = 20

def extract_crops():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(
        LABEL_DIR.glob("*_post_disaster.json")
    )

    counts = Counter()
    skipped = 0

    print("Creating experimental crops...")
    print("Margin:", MARGIN, "pixels")
    print("Total annotation files:", len(annotation_files))

    for file_number, annotation_file in enumerate(annotation_files, 1):

        image_path = IMAGE_DIR / (annotation_file.stem + ".png")

        with open(annotation_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        for index, feature in enumerate(data["features"]["xy"]):

            properties = feature["properties"]
            subtype = properties.get("subtype")

            if properties.get("feature_type") != "building":
                continue

            if subtype not in CLASS_NAMES:
                skipped += 1
                continue

            polygon = wkt.loads(feature["wkt"])
            min_x, min_y, max_x, max_y = polygon.bounds

            left = max(0, int(min_x) - MARGIN)
            top = max(0, int(min_y) - MARGIN)
            right = min(image.width, int(max_x) + MARGIN + 1)
            bottom = min(image.height, int(max_y) + MARGIN + 1)

            if right - left < 8 or bottom - top < 8:
                skipped += 1
                continue

            crop = image.crop((left, top, right, bottom))

            class_name = CLASS_NAMES[subtype]
            class_dir = OUTPUT_DIR / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            output_name = f"{annotation_file.stem}_{index}.png"
            crop.save(class_dir / output_name)

            counts[class_name] += 1

        image.close()

        if file_number % 100 == 0:
            print(f"Processed {file_number}/{len(annotation_files)} files")

    print("\nExperimental crop extraction complete!")

    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")

    print("Skipped:", skipped)
    print("Total saved:", sum(counts.values()))
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    extract_crops()
