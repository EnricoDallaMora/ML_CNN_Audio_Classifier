import torch

def compute_class_weights_from_items(train_items, num_classes=10):
    counts = torch.zeros(num_classes, dtype=torch.long)
    for it in train_items:
        counts[it["classID"]] += 1

    total = counts.sum().float()
    weights = total / (num_classes * counts.float().clamp_min(1.0))
    return weights, counts