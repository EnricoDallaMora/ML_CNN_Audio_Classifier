from tqdm import tqdm
import torch


# ----------------------------
# Mean / Std over TRAIN paths only
# ----------------------------
@torch.no_grad()
def compute_dataset_mean_std(pt_paths):
    """
    Computes mean/std over obj["mel"] across the provided list of paths.
    """
    sum_ = 0.0
    sum_sq = 0.0
    count = 0

    for path in tqdm(pt_paths, desc="Computing mean/std"):
        obj = torch.load(path, weights_only=True)
        x = obj["mel"].float()

        if x.ndim == 2:
            x = x.unsqueeze(0)

        sum_ += x.sum().item()
        sum_sq += (x * x).sum().item()
        count += x.numel()

    mean = sum_ / count
    var = sum_sq / count - mean * mean
    std = (var ** 0.5)

    return float(mean), float(std)

