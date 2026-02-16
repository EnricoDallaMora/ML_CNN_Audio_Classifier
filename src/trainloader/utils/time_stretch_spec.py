import random
import torch.nn.functional as F

def time_stretch_spec(x, min_rate=0.9, max_rate=1.1):
    """
    Approximate time stretch by resampling along time axis using interpolation.
    x: [1, H, W] -> [1, H, W] (we resize back to original W)
    """
    rate = random.uniform(min_rate, max_rate)
    if abs(rate - 1.0) < 1e-6:
        return x

    _, H, W = x.shape
    new_W = max(2, int(round(W * rate)))

    # interpolate needs [N,C,H,W]
    x4 = x.unsqueeze(0)  # [1,1,H,W]
    x_st = F.interpolate(x4, size=(H, new_W), mode="bilinear", align_corners=False)

    # resize back to original W to keep network shape fixed
    x_back = F.interpolate(x_st, size=(H, W), mode="bilinear", align_corners=False)
    return x_back.squeeze(0)