import random
import torch


def time_shift_spec(x, max_shift=12):
    """
    x: [1, H, W] log-mel
    shifts along time (W). Positive shifts move right.
    """
    if max_shift <= 0:
        return x
    shift = random.randint(-max_shift, max_shift)
    return torch.roll(x, shifts=shift, dims=-1)