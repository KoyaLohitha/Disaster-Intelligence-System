
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path(
    r"D:\Disaster-Intelligence-Data\processed\event_dataset"
)

def get_events(split):
    events = set()

    for class_folder in (DATASET_DIR / split).iterdir():
        if not class_folder.is_dir():
            continue

        for image_path in class_folder.glob("*.png"):
            # Example: guatemala-volcano_00000000_post_disaster_0
            # Event name: guatemala-volcano
            filename = image_path.stem
            event_name = filename.split("_")[0]
            events.add(event_name)

    return events


train_events = get_events("train")
validation_events = get_events("validation")

overlap = train_events.intersection(validation_events)

print("Training events:", len(train_events))
print("Validation events:", len(validation_events))
print("Events appearing in both:", len(overlap))

if overlap:
    print("\nOverlapping events:")
    for event in sorted(overlap):
        print(event)
else:
    print("\nNo overlapping events found!")
