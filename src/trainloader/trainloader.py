from torch.utils.data import DataLoader

from .utils.dataset_mean_std import compute_dataset_mean_std
from .utils.index_pt_files import index_pt_files
from .utils.compute_class_weights import compute_class_weights_from_items
from .dataset import UrbanSoundPTDataset



# ----------------------------
# Main loader factory
# ----------------------------
def make_loaders(
    root_dir,
    test_fold,
    batch_size=32,
    num_workers=0,
    pin_memory=True,
    use_specaugment=True,
    use_weighted_loss=False,   # just returns weights so you can pass to loss
):
    all_items = index_pt_files(root_dir)

    train_items = [it for it in all_items if it["fold"] != test_fold]
    test_items = [it for it in all_items if it["fold"] == test_fold]

    # mean/std ONLY on train folds (no leakage)
    train_paths = [it["path"] for it in train_items]
    mean, std = compute_dataset_mean_std(train_paths)
    print(f"Fold {test_fold}: train mean={mean:.4f}, std={std:.4f}")

    train_ds = UrbanSoundPTDataset(
        items=train_items,
        normalize=True,
        mean=mean,
        std=std,

        # -----------------------------
        # SpecAugment
        # -----------------------------
        specaugment=use_specaugment,
        p_specaugment=0.5,

        # -----------------------------
        # Time Shift
        # -----------------------------
        aug_time_shift=True,
        max_time_shift=12,
        p_time_shift=0.5,

        # -----------------------------
        # Random Gain
        # -----------------------------
        aug_gain=True,
        gain_db=3.0,          # milder than 6.0
        p_gain=0.3,

        # -----------------------------
        # Add Noise
        # -----------------------------
        aug_noise=True,
        noise_std=0.03,       # small noise (0.5 was WAY too large)
        p_noise=0.2,

        # -----------------------------
        # Time Stretch
        # -----------------------------
        aug_time_stretch=True,
        stretch_min=0.97,
        stretch_max=1.03,
        p_time_stretch=0.2,
    )


    test_ds = UrbanSoundPTDataset(
        items=test_items,
        normalize=True,
        specaugment=False,
        mean=mean,
        std=std,

        # No augmentation on test
        aug_time_shift=False,
        aug_gain=False,
        aug_noise=False,
        aug_time_stretch=False,
    )



    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # optional: compute weights without loading tensors
    class_weights, class_counts = None, None
    if use_weighted_loss:
        class_weights, class_counts = compute_class_weights_from_items(train_items, num_classes=10)

    return train_loader, test_loader, (class_weights, class_counts)
