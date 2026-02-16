from pathlib import Path
import tarfile


def extract_if_needed(archive_path: Path, extract_to: Path, expected_dir: str):
    target = extract_to / expected_dir
    if target.exists():
        print(f"{expected_dir} already extracted, skipping.")
        return

    print(f"Extracting {archive_path}...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=extract_to)
    print("Done.")

def main():
    archive = Path("data/raw/UrbanSound8K.tar.gz")
    extract_if_needed(
        archive_path=archive,
        extract_to=archive.parent,
        expected_dir="UrbanSound8K"
    )

if __name__ == "__main__":
    main()