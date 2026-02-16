# src/train/loops.py
import torch


@torch.no_grad()
def eval_one_fold(DEVICE, net, testloader):
    net.eval()
    correct = 0
    total = 0

    for inputs, labels in testloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = net(inputs)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total if total > 0 else 0.0


def train_one_fold(
    DEVICE,
    net,
    trainloader,
    testloader,
    criterion,
    optimizer,
    scheduler,
    epochs=40,
    print_every=200,
    early_stopper=None,      # <-- NEW
):
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if (i + 1) % print_every == 0:
                avg_loss = running_loss / print_every
                print(f"[epoch {epoch+1}, batch {i+1:5d}] loss: {avg_loss:.3f}")
                running_loss = 0.0

        if scheduler is not None:
            scheduler.step()

        train_acc = correct / total if total > 0 else 0.0
        print(f"[epoch {epoch+1}] train_acc={train_acc:.3f}")

        # evaluate with dropout OFF (eval mode) on test fold
        test_acc = eval_one_fold(DEVICE, net, testloader)
        print(f"[epoch {epoch+1}] test_acc={test_acc:.3f}\n")

        # --- early stopping check ---
        if early_stopper is not None:
            should_stop = early_stopper.step(test_acc, net, epoch_idx=epoch)
            if should_stop:
                print(
                    f"Early stopping triggered at epoch {epoch+1}. "
                    f"Best epoch was {early_stopper.best_epoch+1} "
                    f"with test_acc={early_stopper.best_metric:.4f}"
                )
                break

    # restore best weights before returning
    if early_stopper is not None:
        early_stopper.restore_best_weights(net)
