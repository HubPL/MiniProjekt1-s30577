import random
import json
import os

import matplotlib.pyplot as plt
import streamlit as st
import torch

try:
    from src.data import get_dataloaders
    from src.models import build_model
except ModuleNotFoundError:
    from data import get_dataloaders
    from models import build_model


def run():
    st.set_page_config(page_title="MiniProjekt CV", layout="wide")
    st.title("Computer Vision - Oxford-IIIT Pet")
    st.caption("Frontend tylko do prezentacji gotowych wynikow")

    outputs_dir = "outputs"
    model_folders = []
    if os.path.exists(outputs_dir):
        for entry in sorted(os.listdir(outputs_dir)):
            full_path = os.path.join(outputs_dir, entry)
            if os.path.isdir(full_path):
                model_folders.append(entry)

    if not model_folders:
        st.warning("Brak folderow modeli w outputs/. Utworz np. outputs/model_1 i wrzuc tam model.pt oraz metrics.json")
        return

    selected_folder = st.selectbox("Wybierz folder modelu", model_folders, index=0)
    model_path = os.path.join(outputs_dir, selected_folder, "model.pt")
    metrics_path = os.path.join(outputs_dir, selected_folder, "metrics.json")

    if not os.path.exists(model_path) or not os.path.exists(metrics_path):
        st.warning(
            f"Brak plikow modelu/metryk w {os.path.join(outputs_dir, selected_folder)}. "
            "Potrzebne pliki: model.pt i metrics.json"
        )
        return

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    # Backward compatibility: stary format mial history bezposrednio na gorze.
    if "history" in metrics_data:
        history = metrics_data["history"]
        final_test_metrics = metrics_data.get("final_test_metrics", {})
    else:
        history = metrics_data
        final_test_metrics = {}

    checkpoint = torch.load(model_path, map_location="cpu")
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    architecture = checkpoint.get("architecture", "simple")

    model = build_model(architecture=architecture, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, test_loader, _, _ = get_dataloaders()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    st.subheader("Metryki")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final test accuracy", f"{history['test_acc'][-1]:.4f}")
    c2.metric("Best test accuracy", f"{max(history['test_acc']):.4f}")
    c3.metric("Final macro precision", f"{final_test_metrics.get('macro_precision', 0.0):.4f}")
    c4.metric("Final macro recall", f"{final_test_metrics.get('macro_recall', 0.0):.4f}")
    c5.metric("Final macro F1", f"{final_test_metrics.get('macro_f1', 0.0):.4f}")

    st.subheader("Wykresy modelu")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    axs[0].plot(history["train_loss"], label="train_loss")
    axs[0].plot(history["test_loss"], label="test_loss")
    axs[0].set_title("Loss")
    axs[0].legend()

    axs[1].plot(history["train_acc"], label="train_acc")
    axs[1].plot(history["test_acc"], label="test_acc")
    axs[1].set_title("Accuracy")
    axs[1].legend()

    has_extra_lines = False
    if "test_macro_precision" in history:
        axs[2].plot(history["test_macro_precision"], label="test_macro_precision")
        has_extra_lines = True
    if "test_macro_recall" in history:
        axs[2].plot(history["test_macro_recall"], label="test_macro_recall")
        has_extra_lines = True
    if "test_macro_f1" in history:
        axs[2].plot(history["test_macro_f1"], label="test_macro_f1")
        has_extra_lines = True
    axs[2].set_title("Dodatkowe metryki")
    if has_extra_lines:
        axs[2].legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Wyniki na 5 losowych zdjęciach z datasetu")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    images_pool = []
    with torch.no_grad():
        for images, labels in test_loader:
            images_pool.extend(list(zip(images, labels)))
            if len(images_pool) >= 100:
                break

        sample_count = min(5, len(images_pool))
        samples = random.sample(images_pool, k=sample_count)
        cols = st.columns(5)
        for i, (img, label) in enumerate(samples):
            logits = model(img.unsqueeze(0).to(device))
            pred_idx = torch.argmax(logits, dim=1).item()

            img_vis = img.cpu() * std + mean
            img_vis = torch.clamp(img_vis, 0, 1).permute(1, 2, 0).numpy()

            cols[i].image(img_vis, width="stretch")
            cols[i].write(f"True: {class_names[label.item()]}")
            cols[i].write(f"Pred: {class_names[pred_idx]}")


if __name__ == "__main__":
    run()
