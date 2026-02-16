from torch.utils.data import Dataset
import torch
import random

from src.trainloader.utils.spec_augment import spec_augment
from src.trainloader.utils.time_shift_spec import time_shift_spec
from src.trainloader.utils.random_gain_spec import random_gain_logspec
from src.trainloader.utils.add_noise_spec import add_noise_logspec
from src.trainloader.utils.time_stretch_spec import time_stretch_spec


class UrbanSoundPTDataset(Dataset):
    def __init__(
        self,
        items,
        normalize=True,
        specaugment=False,
        mean=None,
        std=None,

        # ---- Time shift ----
        aug_time_shift=False,
        max_time_shift=12,
        p_time_shift=0.5,

        # ---- Random gain ----
        aug_gain=False,
        gain_db=3.0,
        p_gain=0.3,

        # ---- Noise ----
        aug_noise=False,
        noise_std=0.03,     # ⚠ lowered from 0.5 (too large)
        p_noise=0.2,

        # ---- Time stretch ----
        aug_time_stretch=False,
        stretch_min=0.97,   # ⚠ milder stretch
        stretch_max=1.03,
        p_time_stretch=0.2,

        # ---- SpecAugment ----
        p_specaugment=0.5,
    ):
        self.items = items
        self.normalize = normalize
        self.specaugment = specaugment
        self.mean = mean
        self.std = std

        self.aug_time_shift = aug_time_shift
        self.max_time_shift = max_time_shift
        self.p_time_shift = p_time_shift

        self.aug_gain = aug_gain
        self.gain_db = gain_db
        self.p_gain = p_gain

        self.aug_noise = aug_noise
        self.noise_std = noise_std
        self.p_noise = p_noise

        self.aug_time_stretch = aug_time_stretch
        self.stretch_min = stretch_min
        self.stretch_max = stretch_max
        self.p_time_stretch = p_time_stretch

        self.p_specaugment = p_specaugment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        meta = self.items[idx]
        path = meta["path"]
        y = int(meta["classID"])

        obj = torch.load(path, weights_only=True)
        x = obj["mel"].float()

        if x.ndim == 2:
            x = x.unsqueeze(0)  # [1, H, W]

        # ----------------------------
        # AUGMENTATIONS (probabilistic)
        # ----------------------------

        if self.aug_gain and random.random() < self.p_gain:
            x = random_gain_logspec(x, gain_db=self.gain_db)

        if self.aug_noise and random.random() < self.p_noise:
            x = add_noise_logspec(x, noise_std=self.noise_std)

        if self.aug_time_shift and random.random() < self.p_time_shift:
            x = time_shift_spec(x, max_shift=self.max_time_shift)

        if self.aug_time_stretch and random.random() < self.p_time_stretch:
            x = time_stretch_spec(x, min_rate=self.stretch_min, max_rate=self.stretch_max)

        if self.specaugment and random.random() < self.p_specaugment:
            x = spec_augment(x)

        # ----------------------------
        # NORMALIZATION (always last)
        # ----------------------------

        if self.normalize:
            if self.mean is not None and self.std is not None:
                x = (x - self.mean) / (self.std + 1e-6)
            else:
                x = x.clamp(min=-80.0, max=0.0)
                x = (x + 80.0) / 80.0

        return x, torch.tensor(y, dtype=torch.long)
