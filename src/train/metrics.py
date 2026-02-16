import torch

ID2CLASS = {
    0: "air_conditioner",
    1: "car_horn",
    2: "children_playing",
    3: "dog_bark",
    4: "drilling",
    5: "engine_idling",
    6: "gun_shot",
    7: "jackhammer",
    8: "siren",
    9: "street_music",
}

@torch.no_grad()
def confusion_matrix(net, dataloader, device, num_classes=10):
    net.eval()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = net(x)
        preds = logits.argmax(dim=1)

        for t, p in zip(y.view(-1), preds.view(-1)):
            cm[int(t), int(p)] += 1

    return cm

def print_confusion_matrix(cm, id2class=ID2CLASS):
    """
    Pretty prints confusion matrix to stdout (so it goes to terminal + log file).
    Rows=true, cols=pred.
    """
    labels = [id2class[i] for i in range(cm.size(0))]
    # shorten names for table readability (optional)
    short = [s[:14].ljust(14) for s in labels]

    # header
    header = " " * 16 + " ".join([s[:6].rjust(6) for s in short])
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(header)

    for i, row in enumerate(cm.tolist()):
        row_str = " ".join([str(v).rjust(6) for v in row])
        print(f"{short[i][:14].ljust(14)} | {row_str}")

    # also print per-class accuracy (recall)
    print("\nPer-class recall:")
    for i in range(cm.size(0)):
        correct = cm[i, i].item()
        total = cm[i, :].sum().item()
        recall = correct / total if total > 0 else 0.0
        print(f"{labels[i]:16s}: {recall:.3f} ({correct}/{total})")
