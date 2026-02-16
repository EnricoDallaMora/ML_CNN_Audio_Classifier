import time
import torch
import torch.nn as nn
import math

from src.net.AudioClassifierNet import AudioClassifierNet
from src.trainloader.trainloader import make_loaders
from src.utils.print_utils import setup_logging
from src.train.loops import train_one_fold, eval_one_fold
from src.train.metrics import confusion_matrix, print_confusion_matrix
from src.train.early_stopping import EarlyStopping   # <-- NEW


def main():
    setup_logging()

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", DEVICE)

    net_tmp = AudioClassifierNet()
    print("Total number of NN parameters (weights and biases):", sum(p.numel() for p in net_tmp.parameters()))

    root_dir = "data/processed"
    epochs = 50
    batch_size = 32
    lr = 0.001
    weight_decay = 1e-4
    print_every = 200

    fold_accuracies = []

    for test_fold in range(1, 11):
        fold_start = time.perf_counter()

        trainloader, testloader, (class_weights, class_counts) = make_loaders(
            root_dir=root_dir,
            test_fold=test_fold,
            batch_size=batch_size,
            use_specaugment=True,
            use_weighted_loss=True,
        )

        if class_weights is not None:
            print("class counts:", class_counts.tolist())
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
        else:
            criterion = nn.CrossEntropyLoss()

        net = AudioClassifierNet().to(DEVICE)

        optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Early stopping: stop if test_acc doesn't improve for N epochs
        early_stopper = EarlyStopping(patience=25, min_delta=1e-4, mode="max")

        train_one_fold(
            DEVICE=DEVICE,
            net=net,
            trainloader=trainloader,
            testloader=testloader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=epochs,
            print_every=print_every,
            early_stopper=early_stopper,
        )

        # net already restored to best epoch weights (because of early_stopper.restore_best_weights)
        acc = eval_one_fold(DEVICE, net, testloader)
        fold_accuracies.append(acc)

        conf_mat = confusion_matrix(net, testloader, DEVICE, num_classes=10)
        print_confusion_matrix(conf_mat)

        save_path = f"models/model_testfold_{test_fold}.pt"
        torch.save(net.state_dict(), save_path)

        fold_time = time.perf_counter() - fold_start
        print(f"\n\n\nTest fold {test_fold}: accuracy={acc:.4f} | time={fold_time:.2f}s | saved={save_path}\n\n\n")

    avg_acc = sum(fold_accuracies) / len(fold_accuracies) if fold_accuracies else 0.0
    var = sum((a - avg_acc) ** 2 for a in fold_accuracies) / len(fold_accuracies)
    std = math.sqrt(var)

    print(f"CV accuracy (mean ± std): {avg_acc:.4f} ± {std:.4f}  (population std)")
    print(f"CV fold accuracies: {[round(a, 4) for a in fold_accuracies]}")


if __name__ == "__main__":
    main()
