from pathlib import Path
import soundata

def main():
    repo_root = Path(__file__).resolve().parents[1]
    data_home = repo_root / "data" / "raw"

    dataset = soundata.initialize("urbansound8k", data_home=str(data_home))
    dataset.download()
    dataset.validate()

    clip = dataset.choice_clip()
    print(clip)

if __name__ == "__main__":
    main()
   