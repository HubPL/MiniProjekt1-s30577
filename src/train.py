import torch
import torch.nn as nn
import torch.optim as optim
import os
import json

try:
    from src.data import get_dataloaders
    from src.evaluate import evaluate
    from src.models import build_model
except ModuleNotFoundError:
    from data import get_dataloaders
    from evaluate import evaluate
    from models import build_model


def train(epochs=5, model_name="model_1", architecture="simple", lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader, class_names, num_classes = get_dataloaders()

    model = build_model(architecture=architecture, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "test_macro_precision": [],
        "test_macro_recall": [],
        "test_macro_f1": [],
    }
    final_eval = None

    print(f"Start treningu na urzadzeniu: {device}")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total
        eval_metrics = evaluate(model, test_loader, device)
        test_loss = eval_metrics["loss"]
        test_acc = eval_metrics["accuracy"]
        final_eval = eval_metrics

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["test_macro_precision"].append(eval_metrics["macro_precision"])
        history["test_macro_recall"].append(eval_metrics["macro_recall"])
        history["test_macro_f1"].append(eval_metrics["macro_f1"])

        print(
            f"Epoka {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} f1_macro={eval_metrics['macro_f1']:.4f}"
        )

    model_dir = os.path.join("outputs", model_name)
    os.makedirs(model_dir, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "num_classes": num_classes,
            "architecture": architecture,
        },
        os.path.join(model_dir, "model.pt"),
    )

    metrics_payload = {
        "history": history,
        "final_test_metrics": {
            "loss": final_eval["loss"],
            "accuracy": final_eval["accuracy"],
            "macro_precision": final_eval["macro_precision"],
            "macro_recall": final_eval["macro_recall"],
            "macro_f1": final_eval["macro_f1"],
        },
        "per_class_accuracy": [
            {"class_name": class_names[i], "accuracy": final_eval["per_class_accuracy"][i]}
            for i in range(num_classes)
        ],
        "confusion_matrix": final_eval["confusion_matrix"],
    }

    with open(os.path.join(model_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        "Finalne metryki testowe | "
        f"acc={final_eval['accuracy']:.4f}, "
        f"precision_macro={final_eval['macro_precision']:.4f}, "
        f"recall_macro={final_eval['macro_recall']:.4f}, f1_macro={final_eval['macro_f1']:.4f}"
    )
    return model, history, class_names, test_loader, device


if __name__ == "__main__":
    train()
