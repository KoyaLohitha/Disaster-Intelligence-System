
import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\raw\xbd\train")
LABEL_DIR = DATA_DIR / "labels"

def inspect_annotations():
    files = sorted(LABEL_DIR.glob("*_post_disaster.json"))[:20]

    total_counts = Counter()

    for annotation_file in files:
        with open(annotation_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        for feature in data["features"]["lng_lat"]:
            properties = feature["properties"]

            if properties.get("feature_type") == "building":
                category = properties.get("subtype", "unknown")
                total_counts[category] += 1

    print("Files inspected:", len(files))
    print("\nBuilding damage categories:")

    for category, count in sorted(total_counts.items()):
        print(f"{category}: {count}")

if __name__ == "__main__":
    inspect_annotations()
