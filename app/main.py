from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def main():
    config = load_config()

    print("=" * 50)
    print(config["project"]["name"])
    print("Version:", config["project"]["version"])
    print("Model:", config["model"]["architecture"])
    print("Number of classes:", config["model"]["num_classes"])
    print("=" * 50)
    print("Project configuration loaded successfully!")

if __name__ == "__main__":
    main()