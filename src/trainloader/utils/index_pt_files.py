import torch
from pathlib import Path
from tqdm import tqdm


# ----------------------------
# Build metadata once, then split by folds
# ----------------------------
def index_pt_files(root_dir):
    """
    Reads each .pt ONCE to collect fold + classID.
    Returns list of items: {"path": Path, "fold": int, "classID": int}
    """
    root_dir = Path(root_dir)
    all_files = sorted(root_dir.glob("*.pt"))
    if not all_files:
        raise FileNotFoundError(f"No .pt files found in {root_dir}")

    items = []
    for p in tqdm(all_files, desc="Indexing .pt metadata"):
        obj = torch.load(p, weights_only=True)
        items.append(
            {
                "path": p,
                "fold": int(obj["fold"]),
                "classID": int(obj["classID"]),
            }
        )
    return items