import torch

def add_noise_logspec(x, noise_std=0.5):
    """
    Adds Gaussian noise to log-mel.
    noise_std is in "dB units" if your log-mel is dB.
    """
    if noise_std <= 0:
        return x
    return x + torch.randn_like(x) * noise_std