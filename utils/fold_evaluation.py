"""One held-out evaluation per fold, after fixed-length training."""
import os

import torch
from sklearn.metrics import roc_auc_score


def save_epoch(model, directory, fold, epoch):
    net = model.module if isinstance(model, torch.nn.DataParallel) else model
    torch.save(net.state_dict(), os.path.join(directory, f"{epoch}_{fold}_net.pth"))


@torch.no_grad()
def evaluate_fold(model, loader, device, *, paired=False):
    model.eval()
    keys = ("mri_x_lb", "pet_x_lb", "atlas_x_lb") if paired else ("x_lb", "atlas_x_lb")
    labels, probabilities = [], []
    correct = 0
    for item in loader:
        inputs = [item[key].to(device) for key in keys]
        logits = model(*inputs)[0]
        target = item["y_lb"].to(device)
        correct += (logits.argmax(dim=1) == target).sum().item()
        labels.extend(target.tolist())
        probabilities.extend(logits.softmax(dim=1)[:, 1].tolist())
    if set(labels) != {0, 1}:
        raise ValueError("Each test fold must contain both binary classes to compute AUC")
    return correct / len(labels), roc_auc_score(labels, probabilities)
