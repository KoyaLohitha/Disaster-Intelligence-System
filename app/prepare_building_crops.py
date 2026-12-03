
import json
from pathlib import Path
from collections import Counter

from PIL import Image
from shapely import wkt

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\raw\xbd\train")
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

OUTPUT_DIR = Path(r"D:\Disaster-Intelligence-Data\processed\building_crops")

CLASS_NAMES = {
    "no-damage": "No_Damage",
    "minor-damage": "Minor_Damage",
    "major-damage": "Major_Damage",
    "destroyed": "Destroyed",
}

def extract_crops():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(LABEL_DIR.glob("*_post_disaster.json"))

    counts = Counter()
    skipped = 0

    print("Processing first 500 satellite images...")

    for annotation_file in annotation_files:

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

            margin = 5

            left = max(0, int(min_x) - margin)
            top = max(0, int(min_y) - margin)
            right = min(image.width, int(max_x) + margin + 1)
            bottom = min(image.height, int(max_y) + margin + 1)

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

    print("\nProcessing complete!")
    print("Images processed:", len(annotation_files))
    print("\nBuilding crops by category:")

    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")

    print("\nUnclassified or skipped buildings:", skipped)
    print("Total saved:", sum(counts.values()))
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    extract_crops()
