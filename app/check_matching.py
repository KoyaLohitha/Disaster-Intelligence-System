
from pathlib import Path

DATA_DIR = Path(r"D:\Disaster-Intelligence-Data\raw\xbd\train")

IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

label_files = list(LABEL_DIR.glob("*_post_disaster.json"))

matched = 0
missing = []

for label_file in label_files:
    image_name = label_file.stem + ".png"
    image_path = IMAGE_DIR / image_name

    if image_path.exists():
        matched += 1
    else:
        missing.append(image_name)

print("Post-disaster annotation files:", len(label_files))
print("Matching images:", matched)
print("Missing images:", len(missing))

if missing:
    print("\nFirst missing filenames:")
    for name in missing[:10]:
        print(name)
else:
    print("\nAll post-disaster annotations have matching images!")
