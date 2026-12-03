
from pathlib import Path

DATA_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2"
)

SPLITS = ["train", "validation"]

CLASSES = [
    "Destroyed",
    "Major_Damage",
    "Minor_Damage",
    "No_Damage"
]

def main():

    print("Checking V2 event dataset...")

    if not DATA_DIR.exists():
        print("ERROR: Dataset folder not found!")
        return

    total_images = 0

    for split in SPLITS:

        split_dir = DATA_DIR / split

        print(f"\n========== {split.upper()} ==========")

        if not split_dir.exists():
            print("ERROR: Split folder missing!")
            return

        split_total = 0

        for class_name in CLASSES:

            class_dir = split_dir / class_name

            if not class_dir.exists():
                print(f"{class_name}: MISSING")
                continue

            image_count = sum(
                1 for path in class_dir.iterdir()
                if path.suffix.lower() in [".png", ".jpg", ".jpeg"]
            )

            print(f"{class_name}: {image_count}")
            split_total += image_count

        print("Split total:", split_total)
        total_images += split_total

    print("\n========== FINAL REPORT ==========")
    print("Total images:", total_images)

    if total_images == 159794:
        print("SUCCESS: All V2 images are accounted for!")
    else:
        print("WARNING: Image count differs from expected total.")

if __name__ == "__main__":
    main()
