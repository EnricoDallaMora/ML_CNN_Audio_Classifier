import sys
from pathlib import Path
import datetime


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()










def setup_logging(log_dir="logs", base_name="performances"):
    log_dir = Path(log_dir)
    log_dir.mkdir(exist_ok=True)

    existing = sorted(log_dir.glob(f"{base_name}*.txt"))

    if not existing:
        next_idx = 1
    else:
        numbers = []
        for f in existing:
            stem = f.stem.replace(base_name, "")
            if stem.isdigit():
                numbers.append(int(stem))
        next_idx = max(numbers) + 1 if numbers else 1

    filename = log_dir / f"{base_name}{next_idx:02d}.txt"

    file = open(filename, "w", encoding="utf-8")

    # Tee: write to terminal AND file
    sys.stdout = Tee(sys.__stdout__, file)

    print("=" * 60)
    print("Run started at:", datetime.datetime.now())
    print("Logging to:", filename)
    print("=" * 60)

    return file  # optional, in case you want to close later
