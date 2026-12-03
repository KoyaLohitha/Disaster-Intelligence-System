
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter

SOURCE_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\building_crops_v2"
)

OUTPUT_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset_v2"
)

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

def main():

    random.seed(RANDOM_SEED)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source folder not found: {SOURCE_DIR}")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "Please do not overwrite an existing dataset."
        )

    # Group image files by disaster event.
    event_files = defaultdict(list)

    for class_dir in SOURCE_DIR.iterdir():

        if not class_dir.is_dir():
            continue

        for image_path in class_dir.glob("*.png"):

            # Event name is the filename portion before the first underscore.
            event_name = image_path.name.split("_")[0]

            event_files[event_name].append(
                (image_path, class_dir.name)
            )

    events = sorted(event_files.keys())

    if len(events) < 2:
        raise ValueError("Not enough events for a train/validation split.")

    random.shuffle(events)

    train_count = max(
        1,
        min(len(events) - 1, int(len(events) * TRAIN_RATIO))
    )

    train_events = set(events[:train_count])
    val_events = set(events[train_count:])

    print("Total events:", len(events))
    print("Training events:", len(train_events))
    print("Validation events:", len(val_events))

    # Copy crops into their event-level split folders.
    counts = {
        "train": Counter(),
        "validation": Counter()
    }

    for split_name, selected_events in [
        ("train", train_events),
        ("validation", val_events)
    ]:

        for event in selected_events:

            for image_path, class_name in event_files[event]:

                destination_dir = (
                    OUTPUT_DIR / split_name / class_name
                )

                destination_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.copy2(
                    image_path,
                    destination_dir / image_path.name
                )

                counts[split_name][class_name] += 1

    overlap = train_events.intersection(val_events)

    print("\n========== SPLIT REPORT ==========")

    print("\nTraining counts:")
    for class_name, count in sorted(counts["train"].items()):
        print(f"{class_name}: {count}")

    print("\nValidation counts:")
    for class_name, count in sorted(counts["validation"].items()):
        print(f"{class_name}: {count}")

    print("\nTrain/validation event overlap:", len(overlap))
    print("Output folder:", OUTPUT_DIR)

    if overlap:
        print("WARNING: Event overlap detected!")
    else:
        print("SUCCESS: No event overlap!")

if __name__ == "__main__":
    main()
