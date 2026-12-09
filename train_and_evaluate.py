"""
FloraVision AI - İki Aşamalı Transfer Learning Eğitim, Karşılaştırma ve Görsel Analiz Boru Hattı
- Ana Model: EfficientNet-B0 (Aşama 1: Frozen Backbone -> Aşama 2: Progressive Fine-Tuning)
- Karşılaştırma Modelleri: MobileNetV3-Large ve ResNet50
- Hiç Görülmemiş Test Veri Seti Değerlendirmesi, Grad-CAM Isı Haritaları, t-SNE ve ROC Analizi
"""

import json
import os
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / ".torch_cache"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/floravision_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
import torch
import torch.multiprocessing as mp
import torch.nn as nn

mp.set_sharing_strategy("file_system")
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from torchvision import datasets

from botanik_bilgi import BOTANICAL_DB, CLASS_KEYS, CLASS_NAMES_TR
from models_and_gradcam import (
    GradCAM,
    build_transfer_model,
    extract_penultimate_features,
    get_target_conv_layer,
    get_transforms,
    overlay_gradcam_on_image,
    set_transfer_learning_stage,
)

BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "data" / "split"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
PLOTS_DIR = OUT_DIR / "plots"
SAMPLES_DIR = OUT_DIR / "samples"
METRICS_PATH = OUT_DIR / "metrics.json"

SEED = 42

# Grafik estetiği
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False
PALETTE = ["#10b981", "#f59e0b", "#f43f5e", "#f97316", "#8b5cf6"]


def seed_everything(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        path = self.imgs[index][0]
        return img, label, path


def get_dataloaders(batch_size=32, num_workers=4):
    train_tf, eval_tf, _ = get_transforms()
    train_ds = ImageFolderWithPaths(SPLIT_DIR / "train", transform=train_tf)
    val_ds = ImageFolderWithPaths(SPLIT_DIR / "val", transform=eval_tf)
    test_ds = ImageFolderWithPaths(SPLIT_DIR / "test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs, all_paths = [], [], [], []

    with torch.no_grad():
        for imgs, labels, paths in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)

            total_loss += loss.item() * imgs.size(0)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(probs.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_paths.extend(paths)

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return {
        "loss": float(avg_loss),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "paths": all_paths,
    }


def train_two_stage_model(arch, train_loader, val_loader, device, stage1_epochs=5, stage2_epochs=10):
    print(f"\n{'='*72}")
    print(f"MODEL EĞİTİMİ BAŞLIYOR: {arch.upper()} (Cihaz: {device})")
    print(f"{'='*72}")

    model = build_transfer_model(arch=arch, num_classes=len(CLASS_KEYS), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {
        "epoch": [],
        "stage": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_epoch = 1
    best_path = MODELS_DIR / f"{arch}_best.pt"
    t_start = time.perf_counter()

    for stage, num_epochs, base_lr in [(1, stage1_epochs, 1e-3), (2, stage2_epochs, 1.5e-4)]:
        set_transfer_learning_stage(model, arch, stage=stage)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable_params)
        n_total = sum(p.numel() for p in model.parameters())
        stage_title = "Aşama 1: Özellik Çıkarımı (Frozen Backbone)" if stage == 1 else "Aşama 2: Fine-Tuning (İnce Ayar)"
        print(f"\n>>> {stage_title} | Eğitilebilir Parametre: {n_trainable:,} / {n_total:,} | LR: {base_lr}")

        optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=base_lr * 0.1)

        for ep in range(1, num_epochs + 1):
            global_ep = len(history["epoch"]) + 1
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for imgs, labels, _ in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += loss.item() * imgs.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += imgs.size(0)

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            train_loss = running_loss / total
            train_acc = correct / total
            val_res = evaluate_model(model, val_loader, criterion, device)

            history["epoch"].append(global_ep)
            history["stage"].append(stage)
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_res["loss"], 4))
            history["train_acc"].append(round(train_acc * 100, 2))
            history["val_acc"].append(round(val_res["accuracy"] * 100, 2))
            history["lr"].append(current_lr)

            marker = ""
            if val_res["accuracy"] >= best_val_acc:
                best_val_acc = val_res["accuracy"]
                best_epoch = global_ep
                torch.save(
                    {
                        "arch": arch,
                        "state_dict": model.state_dict(),
                        "classes": CLASS_KEYS,
                        "best_val_acc": best_val_acc,
                        "best_epoch": best_epoch,
                    },
                    best_path,
                )
                marker = " ★ [EN İYİ]"

            print(
                f"Epoch {global_ep:02d} (S{stage}) | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:6.2f}% | "
                f"Val Loss: {val_res['loss']:.4f} Acc: {val_res['accuracy']*100:6.2f}%{marker}"
            )

    train_time_sec = time.perf_counter() - t_start

    # En iyi ağırlıkları yükle
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])

    # Tek görsel çıkarım hızı (ms) ölçümü
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = ((time.perf_counter() - t0) / 40.0) * 1000.0

    size_mb = best_path.stat().st_size / (1024 * 1024)
    total_params = sum(p.numel() for p in model.parameters())

    return model, history, {
        "arch": arch,
        "best_val_acc": round(best_val_acc * 100, 2),
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time_sec, 1),
        "inference_ms": round(latency_ms, 2),
        "model_size_mb": round(size_mb, 2),
        "total_params_m": round(total_params / 1e6, 2),
    }


def plot_dataset_overview(dataset_summary):
    fig = plt.figure(figsize=(16, 7), facecolor="#f8fafc")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.45], wspace=0.18)

    # Sol: Sınıf dağılımı
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#ffffff")
    tr_names = [CLASS_NAMES_TR[k] for k in CLASS_KEYS]
    train_c = [dataset_summary["classes"][k]["train"] for k in CLASS_KEYS]
    val_c = [dataset_summary["classes"][k]["val"] for k in CLASS_KEYS]
    test_c = [dataset_summary["classes"][k]["test"] for k in CLASS_KEYS]

    x = np.arange(len(CLASS_KEYS))
    w = 0.26
    b1 = ax1.bar(x - w, train_c, width=w, label="Eğitim (%70)", color="#10b981", edgecolor="white")
    b2 = ax1.bar(x, val_c, width=w, label="Doğrulama (%15)", color="#3b82f6", edgecolor="white")
    b3 = ax1.bar(x + w, test_c, width=w, label="Hiç Görülmemiş Test (%15)", color="#f59e0b", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 8, str(h), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(tr_names, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Görüntü Sayısı", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"5 Bitki Türü Veri Seti Dağılımı (Toplam: {dataset_summary['totals']['all']:,} Gerçek Görsel)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax1.set_ylim(0, max(train_c) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, facecolor="white", fontsize=9.5)

    # Sağ: Her sınıftan 3 örnek görsel
    gs_right = gridspec.GridSpecFromSubplotSpec(5, 3, subplot_spec=gs[1], hspace=0.18, wspace=0.08)
    _, _, display_tf = get_transforms()
    for row_idx, cls in enumerate(CLASS_KEYS):
        sample_files = sorted((SPLIT_DIR / "train" / cls).glob("*"))[:3]
        for col_idx, img_path in enumerate(sample_files):
            ax = fig.add_subplot(gs_right[row_idx, col_idx])
            with Image.open(img_path) as im:
                ax.imshow(display_tf(im.convert("RGB")))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(PALETTE[row_idx])
                spine.set_linewidth(2)
            if col_idx == 0:
                ax.set_ylabel(CLASS_NAMES_TR[cls], fontsize=10, fontweight="bold", rotation=0, labelpad=42, va="center")

    fig.suptitle("FloraVision AI — Bitki Veri Seti Dağılımı ve Sınıf Örnekleri", fontsize=15, fontweight="bold", y=0.98)
    out = PLOTS_DIR / "01_veri_seti_ve_ornekler.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")


def plot_augmentation_preview():
    train_tf, _, display_tf = get_transforms()
    sample_img_path = sorted((SPLIT_DIR / "train" / "sunflowers").glob("*"))[2]
    with Image.open(sample_img_path) as im:
        orig = im.convert("RGB")

    fig, axes = plt.subplots(1, 6, figsize=(15, 3.3), facecolor="#f8fafc")
    axes[0].imshow(display_tf(orig))
    axes[0].set_title("Orijinal Görüntü", fontsize=10, fontweight="bold", color="#0f172a")
    axes[0].axis("off")

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    torch.manual_seed(7)
    for i in range(1, 6):
        aug_t = train_tf(orig).permute(1, 2, 0).numpy()
        aug_rgb = np.clip(aug_t * std + mean, 0, 1)
        axes[i].imshow(aug_rgb)
        axes[i].set_title(f"Augmentation #{i}", fontsize=9.5, fontweight="bold", color="#047857")
        axes[i].axis("off")

    fig.suptitle(
        "Veri Çoğaltma (Data Augmentation): Rastgele Kırpma, Döndürme, Yatay Çevirme ve Renk/Işık Çeşitlendirme",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    out = PLOTS_DIR / "02_veri_cogaltma_augmentation.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")


def plot_training_curves(history, stage1_epochs, best_epoch, best_val_acc, test_acc):
    epochs = history["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6), facecolor="#f8fafc")

    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.axvline(stage1_epochs + 0.5, color="#dc2626", linestyle="--", linewidth=2, label="Aşama 2: Fine-Tuning Başlangıcı")
        ax.axvspan(0.8, stage1_epochs + 0.5, color="#e0f2fe", alpha=0.28)
        ax.axvspan(stage1_epochs + 0.5, max(epochs) + 0.3, color="#dcfce7", alpha=0.28)

    # Loss
    ax1.plot(epochs, history["train_loss"], "o-", color="#2563eb", linewidth=2.4, label="Eğitim Kaybı (Train Loss)")
    ax1.plot(epochs, history["val_loss"], "s-", color="#10b981", linewidth=2.4, label="Doğrulama Kaybı (Val Loss)")
    ax1.set_title("Eğitim ve Doğrulama Kayıp (Loss) Eğrisi", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (Label Smoothing=0.05)", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.legend(loc="upper right", fontsize=9.5, frameon=True)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "o-", color="#2563eb", linewidth=2.4, label="Eğitim Doğruluğu (Train Acc %)")
    ax2.plot(epochs, history["val_acc"], "s-", color="#10b981", linewidth=2.6, label="Doğrulama Doğruluğu (Val Acc %)")
    ax2.scatter([best_epoch], [best_val_acc], color="#f59e0b", edgecolor="#111827", s=180, zorder=6, marker="*", label=f"En İyi Val: %{best_val_acc:.2f} (Epoch {best_epoch})")
    ax2.set_title("Eğitim ve Doğrulama Başarı (Accuracy %) Eğrisi", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Doğruluk (%)", fontsize=11, fontweight="bold")
    ax2.set_xticks(epochs)
    ax2.set_ylim(max(65, min(history["train_acc"]) - 5), 101)
    ax2.legend(loc="lower right", fontsize=9.5, frameon=True)

    ax1.text(3.0, 0.34, "Aşama 1\nFrozen Backbone", ha="center", fontsize=9.5, fontweight="bold", color="#0369a1")
    ax1.text(10.5, 0.56, "Aşama 2\nFine-Tuning", ha="center", fontsize=9.5, fontweight="bold", color="#047857")

    fig.suptitle(
        f"EfficientNet-B0 Transfer Learning Eğitim Sonucu — Doğrulama: %{best_val_acc:.2f} | Hiç Görülmemiş Test Başarısı: %{test_acc:.2f}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    out = PLOTS_DIR / "03_egitim_egrileri_egitim_sonucu.png"
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")


def plot_model_comparison(comparison_rows):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), facecolor="#f8fafc")
    plt.subplots_adjust(wspace=0.24)
    names = [r["display_name"].replace("MobileNetV3-Large", "MobileNetV3\nLarge") for r in comparison_rows]
    accs = [r["test_acc"] for r in comparison_rows]
    f1s = [r["test_macro_f1"] for r in comparison_rows]
    sizes = [r["model_size_mb"] for r in comparison_rows]
    latencies = [r["inference_ms"] for r in comparison_rows]
    colors = ["#10b981", "#3b82f6", "#6366f1"]

    # 1. Test Accuracy & F1
    x = np.arange(len(names))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, accs, width=w, label="Test Accuracy (%)", color="#10b981")
    b2 = axes[0].bar(x + w / 2, f1s, width=w, label="Macro F1 (%)", color="#0ea5e9")
    axes[0].set_ylim(80, 101)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontweight="bold", fontsize=9.5)
    axes[0].set_title("Test Doğruluğu ve F1-Skoru (%)", fontweight="bold", fontsize=11.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    # 2. Model Boyutu (MB)
    b3 = axes[1].bar(names, sizes, color=colors, width=0.5)
    axes[1].set_title("Model Ağırlık Boyutu (MB — Düşük Daha İyi)", fontweight="bold", fontsize=11.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f} MB", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, max(sizes) * 1.2)

    # 3. Tek Görüntü Çıkarım Süresi (ms)
    b4 = axes[2].bar(names, latencies, color=colors, width=0.5)
    axes[2].set_title("GPU Çıkarım Süresi (ms / görüntü)", fontweight="bold", fontsize=11.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b4:
        v = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f} ms", ha="center", fontsize=9.5, fontweight="bold")
    axes[2].set_ylim(0, max(latencies) * 1.25)

    fig.suptitle(
        "Transfer Learning Mimari Karşılaştırması: Doğruluk, Model Boyutu ve Çıkarım Hızı Dengesi",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    out = PLOTS_DIR / "04_model_karsilastirma.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")


def plot_confusion_and_roc(y_true, y_pred, y_prob):
    tr_labels = [CLASS_NAMES_TR[k] for k in CLASS_KEYS]
    cm_counts = confusion_matrix(y_true, y_pred)
    cm_norm = cm_counts.astype(float) / cm_counts.sum(axis=1, keepdims=True) * 100.0

    annot = np.empty_like(cm_counts, dtype=object)
    for i in range(len(CLASS_KEYS)):
        for j in range(len(CLASS_KEYS)):
            annot[i, j] = f"{cm_counts[i, j]}\n(%{cm_norm[i, j]:.1f})"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), facecolor="#f8fafc")

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        xticklabels=tr_labels,
        yticklabels=tr_labels,
        cbar_kws={"label": "Sınıf Doğruluk Oranı (%)"},
        ax=ax1,
        annot_kws={"size": 9.5, "weight": "bold"},
        linewidths=1,
        linecolor="white",
    )
    ax1.set_title("Hiç Görülmemiş Test Seti Karmaşıklık Matrisi (Confusion Matrix)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlabel("Modelin Tahmin Ettiği Bitki Sınıfı", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Gerçek Bitki Sınıfı", fontsize=11, fontweight="bold")

    # ROC-AUC
    y_bin = label_binarize(y_true, classes=list(range(len(CLASS_KEYS))))
    roc_aucs = {}
    for i, cls in enumerate(CLASS_KEYS):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc_val = roc_auc_score(y_bin[:, i], y_prob[:, i])
        roc_aucs[cls] = round(float(auc_val), 4)
        ax2.plot(fpr, tpr, linewidth=2.3, color=PALETTE[i], label=f"{CLASS_NAMES_TR[cls]} (AUC = {auc_val:.4f})")

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Rastgele Sınıflandırıcı (0.50)")
    ax2.set_facecolor("#ffffff")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.set_xlim(-0.01, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Doğru Pozitif Oranı (True Positive Rate)", fontsize=11, fontweight="bold")
    ax2.set_title("Çok Sınıflı ROC Eğrileri (One-vs-Rest Test Performansı)", fontsize=12, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", fontsize=9.5, frameon=True)

    out = PLOTS_DIR / "05_karmasiklik_matrisi_ve_roc.png"
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")
    return cm_counts.tolist(), roc_aucs


def plot_per_class_metrics(y_true, y_pred):
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(CLASS_KEYS))))
    tr_labels = [CLASS_NAMES_TR[k] for k in CLASS_KEYS]

    fig, ax = plt.subplots(figsize=(12, 5.2), facecolor="#f8fafc")
    ax.set_facecolor("#ffffff")
    x = np.arange(len(CLASS_KEYS))
    w = 0.25

    b1 = ax.bar(x - w, prec * 100, width=w, label="Kesinlik (Precision %)", color="#0ea5e9")
    b2 = ax.bar(x, rec * 100, width=w, label="Duyarlılık (Recall %)", color="#10b981")
    b3 = ax.bar(x + w, f1 * 100, width=w, label="F1-Skoru (%)", color="#8b5cf6")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{tr_labels[i]}\n(n={sup[i]})" for i in range(len(CLASS_KEYS))], fontsize=10.5, fontweight="bold")
    ax.set_ylim(75, 103)
    ax.set_ylabel("Skor (%)", fontsize=11, fontweight="bold")
    ax.set_title("Bitki Türü Bazında Kesinlik (Precision), Duyarlılık (Recall) ve F1-Skoru", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=10)

    out = PLOTS_DIR / "08_sinif_bazli_performans.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")

    per_class = {}
    for i, cls in enumerate(CLASS_KEYS):
        per_class[cls] = {
            "tr_name": CLASS_NAMES_TR[cls],
            "precision": round(float(prec[i]) * 100, 2),
            "recall": round(float(rec[i]) * 100, 2),
            "f1": round(float(f1[i]) * 100, 2),
            "support": int(sup[i]),
        }
    return per_class


def plot_tsne_embeddings(model, arch, test_loader, device):
    model.eval()
    feats_list, labels_list, preds_list = [], [], []
    with torch.no_grad():
        for imgs, labels, _ in test_loader:
            imgs = imgs.to(device)
            emb = extract_penultimate_features(model, arch, imgs)
            logits = model(imgs)
            preds = logits.argmax(dim=1)
            feats_list.append(emb.cpu().numpy())
            labels_list.append(labels.numpy())
            preds_list.append(preds.cpu().numpy())

    X = np.concatenate(feats_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    p = np.concatenate(preds_list, axis=0)

    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto")
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10.5, 7.5), facecolor="#f8fafc")
    ax.set_facecolor("#ffffff")

    for i, cls in enumerate(CLASS_KEYS):
        mask_ok = (y == i) & (p == i)
        ax.scatter(
            X_2d[mask_ok, 0],
            X_2d[mask_ok, 1],
            c=PALETTE[i],
            label=f"{CLASS_NAMES_TR[cls]} (Doğru)",
            s=52,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )

    mask_err = y != p
    if mask_err.sum() > 0:
        ax.scatter(
            X_2d[mask_err, 0],
            X_2d[mask_err, 1],
            c="#111827",
            marker="X",
            s=110,
            label=f"Hatalı Tahminler (n={int(mask_err.sum())})",
            zorder=8,
        )

    ax.set_title("EfficientNet-B0 Öznitelik Uzayı (1280 Boyut → 2D t-SNE Projeksiyonu)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("t-SNE Bileşen 1", fontsize=11, fontweight="bold")
    ax.set_ylabel("t-SNE Bileşen 2", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5, loc="best")

    out = PLOTS_DIR / "06_tsne_ozellik_uzayi.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")


def select_and_plot_gradcam_predictions(model, arch, test_res, device):
    """
    Hiç görülmemiş Test veri setinden:
      - 5 farklı bitki sınıfından 1'er yüksek güvenli DOĞRU tahmin (5 örnek)
      - Modelin yanıldığı en öğretici 3 YANLIŞ tahmin (3 örnek)
    olmak üzere toplam 8 örnek üzerinde Grad-CAM dikkat analizi üretir ve kaydeder.
    Ayrıca Web arayüzü galerisi için 12 adet küratörlü örnek (8 doğru + 4 yanlış) kaydeder.
    """
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    _, eval_tf, display_tf = get_transforms()

    y_true = test_res["y_true"]
    y_pred = test_res["y_pred"]
    y_prob = test_res["y_prob"]
    paths = test_res["paths"]

    selected_correct = []
    for cls_idx in range(len(CLASS_KEYS)):
        candidates = [
            i for i in range(len(y_true))
            if y_true[i] == cls_idx and y_pred[i] == cls_idx
        ]
        # Yüksek güvenli ve temsili bir örnek seç
        candidates.sort(key=lambda idx: y_prob[idx, cls_idx], reverse=True)
        pick = candidates[min(2, len(candidates) - 1)]
        selected_correct.append(pick)

    wrong_indices = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    # En yüksek güvenle yanıldığı farklı sınıf çiftlerini önceliklendir
    wrong_indices.sort(key=lambda idx: y_prob[idx, y_pred[idx]], reverse=True)
    selected_wrong = []
    seen_pairs = set()
    for idx in wrong_indices:
        pair = (int(y_true[idx]), int(y_pred[idx]))
        if pair not in seen_pairs:
            selected_wrong.append(idx)
            seen_pairs.add(pair)
        if len(selected_wrong) == 4:
            break
    for idx in wrong_indices:
        if idx not in selected_wrong and len(selected_wrong) < 4:
            selected_wrong.append(idx)

    # Ekstra doğru örnekler (web galerisi için)
    extra_correct = []
    for cls_idx in range(len(CLASS_KEYS)):
        candidates = [
            i for i in range(len(y_true))
            if y_true[i] == cls_idx and y_pred[i] == cls_idx and i not in selected_correct
        ]
        if candidates:
            extra_correct.append(candidates[min(5, len(candidates) - 1)])

    target_layer = get_target_conv_layer(model, arch)
    gradcam = GradCAM(model, target_layer)

    def process_sample(idx, tag):
        img_path = Path(paths[idx])
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        cropped = display_tf(rgb)
        inp = eval_tf(rgb).unsqueeze(0).to(device)
        cam_map, probs, pred_idx = gradcam.generate(inp)
        overlay = overlay_gradcam_on_image(cropped, cam_map)

        true_idx = int(y_true[idx])
        is_correct = true_idx == pred_idx
        orig_out = SAMPLES_DIR / f"{tag}_orig.jpg"
        cam_out = SAMPLES_DIR / f"{tag}_gradcam.jpg"
        cropped.save(orig_out, quality=94)
        overlay.save(cam_out, quality=94)

        top3_order = np.argsort(probs)[::-1][:3]
        top3 = [
            {
                "class_key": CLASS_KEYS[int(k)],
                "tr_name": CLASS_NAMES_TR[CLASS_KEYS[int(k)]],
                "prob": round(float(probs[int(k)]) * 100, 2),
            }
            for k in top3_order
        ]

        return {
            "id": tag,
            "source_filename": img_path.name,
            "rel_path": str(img_path.relative_to(BASE_DIR)),
            "orig_sample_path": str(orig_out.relative_to(BASE_DIR)),
            "gradcam_sample_path": str(cam_out.relative_to(BASE_DIR)),
            "true_key": CLASS_KEYS[true_idx],
            "true_tr": CLASS_NAMES_TR[CLASS_KEYS[true_idx]],
            "pred_key": CLASS_KEYS[pred_idx],
            "pred_tr": CLASS_NAMES_TR[CLASS_KEYS[pred_idx]],
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "true_class_prob": round(float(probs[true_idx]) * 100, 2),
            "is_correct": is_correct,
            "top3": top3,
            "cropped_pil": cropped,
            "overlay_pil": overlay,
        }

    showcase_indices = selected_correct[:5] + selected_wrong[:3]
    showcase_records = []
    for n, idx in enumerate(showcase_indices, start=1):
        kind = "dogru" if idx in selected_correct else "yanlis"
        rec = process_sample(idx, f"ornek_{n:02d}_{kind}")
        showcase_records.append(rec)

    gallery_records = [
        {k: v for k, v in r.items() if k not in ("cropped_pil", "overlay_pil")}
        for r in showcase_records
    ]

    # Ek galeri örnekleri
    for extra_i, idx in enumerate(extra_correct[:3] + selected_wrong[3:4], start=9):
        kind = "dogru" if y_true[idx] == y_pred[idx] else "yanlis"
        rec = process_sample(idx, f"ornek_{extra_i:02d}_{kind}")
        gallery_records.append({k: v for k, v in rec.items() if k not in ("cropped_pil", "overlay_pil")})

    gradcam.remove_hooks()

    # 8 Örnekli Büyük Vitrin Görseli (5 Doğru + 3 Yanlış Tahmin + Grad-CAM + Top-3)
    fig = plt.figure(figsize=(20.5, 11.8), facecolor="#f8fafc")
    outer = gridspec.GridSpec(2, 4, hspace=0.38, wspace=0.38)

    for i, rec in enumerate(showcase_records):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[i // 4, i % 4], height_ratios=[1.35, 0.72], hspace=0.18, wspace=0.06
        )
        ax_img = fig.add_subplot(inner[0, 0])
        ax_cam = fig.add_subplot(inner[0, 1])
        ax_bar = fig.add_subplot(inner[1, :])

        ax_img.imshow(rec["cropped_pil"])
        ax_img.set_title("Test Görseli", fontsize=8.5, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        ax_cam.imshow(rec["overlay_pil"])
        ax_cam.set_title("Grad-CAM Odağı", fontsize=8.5, fontweight="bold")
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

        status_color = "#059669" if rec["is_correct"] else "#dc2626"
        badge = "DOĞRU TAHMİN" if rec["is_correct"] else "YANLIŞ TAHMİN"
        for ax_b in (ax_img, ax_cam):
            for sp in ax_b.spines.values():
                sp.set_edgecolor(status_color)
                sp.set_linewidth(2.4)

        ax_img.text(
            1.03,
            1.22,
            f"[{badge}]\nGerçek: {rec['true_tr']} → Tahmin: {rec['pred_tr']} (%{rec['confidence']:.1f})",
            transform=ax_img.transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=status_color,
        )

        # Top-3 yatay olasılık çubuğu
        top3 = rec["top3"][::-1]
        labels_b = [t["tr_name"] for t in top3]
        vals_b = [t["prob"] for t in top3]
        bar_colors = [
            "#10b981" if t["tr_name"] == rec["true_tr"] else ("#ef4444" if t["tr_name"] == rec["pred_tr"] else "#94a3b8")
            for t in top3
        ]
        bars = ax_bar.barh(labels_b, vals_b, color=bar_colors, height=0.58)
        ax_bar.set_xlim(0, 124)
        ax_bar.tick_params(axis="y", labelsize=8.5)
        ax_bar.tick_params(axis="x", labelsize=7.5)
        ax_bar.set_xlabel("Olasılık (%)", fontsize=8)
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
        for b in bars:
            w_val = b.get_width()
            ax_bar.text(w_val + 1.5, b.get_y() + b.get_height() / 2, f"%{w_val:.1f}", va="center", fontsize=8, fontweight="bold")

    fig.suptitle(
        "Modelin Daha Önce Görmediği Test Örnekleri Üzerinde Tahminler ve Grad-CAM Dikkat Analizi (5 Doğru + 3 Hatalı Örnek)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    out = PLOTS_DIR / "07_dogru_ve_yanlis_ornek_tahminler_gradcam.png"
    fig.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {out}")

    return gallery_records


def main():
    seed_everything(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Aktif Donanım: {device} ({gpu_name})")

    with open(BASE_DIR / "data" / "dataset_summary.json", "r", encoding="utf-8") as f:
        dataset_summary = json.load(f)

    plot_dataset_overview(dataset_summary)
    plot_augmentation_preview()

    train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = get_dataloaders(batch_size=32, num_workers=4)
    criterion = nn.CrossEntropyLoss()

    # 1. Ana Model: EfficientNet-B0 (5 Epoch Frozen + 10 Epoch Fine-Tuning)
    eff_model, eff_history, eff_meta = train_two_stage_model(
        "efficientnet_b0", train_loader, val_loader, device, stage1_epochs=5, stage2_epochs=10
    )
    eff_test = evaluate_model(eff_model, test_loader, criterion, device)
    print(
        f"\n★ ANA MODEL (EfficientNet-B0) HİÇ GÖRÜLMEMİŞ TEST SONUCU: "
        f"Accuracy = %{eff_test['accuracy']*100:.2f} | Macro F1 = %{eff_test['macro_f1']*100:.2f}"
    )

    # 2. Karşılaştırma Modelleri: MobileNetV3-Large & ResNet50
    comparison_rows = [
        {
            "arch": "efficientnet_b0",
            "display_name": "EfficientNet-B0\n(Ana Model)",
            "test_acc": round(eff_test["accuracy"] * 100, 2),
            "test_macro_f1": round(eff_test["macro_f1"] * 100, 2),
            **eff_meta,
        }
    ]

    for comp_arch, comp_label in [
        ("mobilenet_v3_large", "MobileNetV3-Large"),
        ("resnet50", "ResNet50"),
    ]:
        c_model, _, c_meta = train_two_stage_model(
            comp_arch, train_loader, val_loader, device, stage1_epochs=4, stage2_epochs=6
        )
        c_test = evaluate_model(c_model, test_loader, criterion, device)
        comparison_rows.append(
            {
                "arch": comp_arch,
                "display_name": comp_label,
                "test_acc": round(c_test["accuracy"] * 100, 2),
                "test_macro_f1": round(c_test["macro_f1"] * 100, 2),
                **c_meta,
            }
        )
        del c_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Görselleştirmeler
    plot_training_curves(
        eff_history,
        stage1_epochs=5,
        best_epoch=eff_meta["best_epoch"],
        best_val_acc=eff_meta["best_val_acc"],
        test_acc=round(eff_test["accuracy"] * 100, 2),
    )
    plot_model_comparison(comparison_rows)
    cm_list, roc_aucs = plot_confusion_and_roc(eff_test["y_true"], eff_test["y_pred"], eff_test["y_prob"])
    per_class_metrics = plot_per_class_metrics(eff_test["y_true"], eff_test["y_pred"])
    plot_tsne_embeddings(eff_model, "efficientnet_b0", test_loader, device)
    gallery_records = select_and_plot_gradcam_predictions(eff_model, "efficientnet_b0", eff_test, device)

    total_test = len(eff_test["y_true"])
    total_correct = int((eff_test["y_true"] == eff_test["y_pred"]).sum())
    total_wrong = total_test - total_correct

    full_metrics = {
        "hardware": gpu_name,
        "dataset": dataset_summary,
        "primary_model": {
            "arch": "efficientnet_b0",
            "name": "EfficientNet-B0 (ImageNet-1K Transfer Learning)",
            "stage1_epochs": 5,
            "stage2_epochs": 10,
            "best_epoch": eff_meta["best_epoch"],
            "best_val_acc": eff_meta["best_val_acc"],
            "test_acc": round(eff_test["accuracy"] * 100, 2),
            "test_loss": round(eff_test["loss"], 4),
            "test_macro_f1": round(eff_test["macro_f1"] * 100, 2),
            "test_total": total_test,
            "test_correct": total_correct,
            "test_wrong": total_wrong,
            "train_time_sec": eff_meta["train_time_sec"],
            "inference_ms": eff_meta["inference_ms"],
            "model_size_mb": eff_meta["model_size_mb"],
            "total_params_m": eff_meta["total_params_m"],
            "history": eff_history,
            "confusion_matrix": cm_list,
            "roc_aucs": roc_aucs,
            "per_class": per_class_metrics,
        },
        "comparison": comparison_rows,
        "sample_predictions": gallery_records,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, ensure_ascii=False, indent=2)

    print(f"\nTüm eğitim, değerlendirme ve görseller başarıyla tamamlandı! Özet dosyası: {METRICS_PATH}")


if __name__ == "__main__":
    main()
