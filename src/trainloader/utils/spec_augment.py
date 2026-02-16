import random

# ----------------------------
# SpecAugment
# ----------------------------
def spec_augment(x, time_mask_param=15, freq_mask_param=4, num_masks=1):
    # x: [1, H, W]
    _, H, W = x.shape

    for _ in range(num_masks):
        # freq mask
        f = random.randint(0, freq_mask_param)
        if f > 0:
            f0 = random.randint(0, max(0, H - f))
            x[:, f0:f0 + f, :] = 0

        # time mask
        t = random.randint(0, time_mask_param)
        if t > 0:
            t0 = random.randint(0, max(0, W - t))
            x[:, :, t0:t0 + t] = 0

    return x









