import torch
import torch.nn as nn


def evaluate(model, dataloader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    num_classes = len(dataloader.dataset.dataset.classes) if hasattr(dataloader.dataset, "dataset") else len(dataloader.dataset.classes)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            predicted = torch.argmax(outputs, dim=1)
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for true_label, pred_label in zip(labels.cpu(), predicted.cpu()):
                confusion[true_label.item(), pred_label.item()] += 1

    eps = 1e-12
    tp = confusion.diag().float()
    pred_pos = confusion.sum(dim=0).float()
    actual_pos = confusion.sum(dim=1).float()

    precision_per_class = tp / (pred_pos + eps)
    recall_per_class = tp / (actual_pos + eps)
    f1_per_class = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class + eps)
    per_class_accuracy = tp / (actual_pos + eps)

    macro_precision = precision_per_class.mean().item()
    macro_recall = recall_per_class.mean().item()
    macro_f1 = f1_per_class.mean().item()

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_accuracy.tolist(),
        "confusion_matrix": confusion.tolist(),
    }
