"""
FloraVision AI - Veri Seti İndirme, Doğrulama ve Katmanlı (Stratified) Bölme Betiği
Veri Seti: TensorFlow / Google Curated Botanical Flower Species Dataset (5 Bitki Türü, ~3.670 Gerçek Görsel)
Kaynak URL: https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
"""

import json
import os
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path
from PIL import Image

from botanik_bilgi import CLASS_KEYS, CLASS_NAMES_TR

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ARCHIVE_PATH = DATA_DIR / "flower_photos.tgz"
EXTRACTED_ROOT = RAW_DIR / "flower_photos"
SPLIT_DIR = DATA_DIR / "split"
SUMMARY_PATH = DATA_DIR / "dataset_summary.json"

DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
SEED = 42


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE_PATH.exists():
        print(f"[1/3] Veri seti indiriliyor: {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)
        size_mb = ARCHIVE_PATH.stat().st_size / (1024 * 1024)
        print(f"      İndirme tamamlandı ({size_mb:.1f} MB).")
    else:
        print(f"[1/3] Arşiv zaten mevcut: {ARCHIVE_PATH}")

    if not EXTRACTED_ROOT.exists():
        print("[2/3] Arşiv çıkartılıyor...")
        with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
            tar.extractall(path=RAW_DIR, filter="data")
        print("      Arşiv başarıyla çıkartıldı.")
    else:
        print(f"[2/3] Ham klasör zaten mevcut: {EXTRACTED_ROOT}")


def create_stratified_splits(train_ratio=0.70, val_ratio=0.15):
    if SPLIT_DIR.exists() and SUMMARY_PATH.exists():
        print(f"[3/3] Bölünmüş veri seti zaten hazır: {SPLIT_DIR}")
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    print("[3/3] Görseller doğrulanıyor ve Katmanlı Train/Val/Test (%70/%15/%15) bölünmesi yapılıyor...")
    rng = random.Random(SEED)

    summary = {
        "dataset_name": "Botanical Plant & Flower Species Dataset (Google / TensorFlow Flowers)",
        "source_url": DATASET_URL,
        "seed": SEED,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "classes": {},
        "totals": {"train": 0, "val": 0, "test": 0, "all": 0},
        "resolutions_sample": [],
    }

    for cls in CLASS_KEYS:
        cls_dir = EXTRACTED_ROOT / cls
        valid_images = []
        for img_path in sorted(cls_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im2:
                    w, h = im2.size
                    if len(summary["resolutions_sample"]) < 200:
                        summary["resolutions_sample"].append([w, h])
                valid_images.append(img_path)
            except Exception as exc:
                print(f"      Atlanan bozuk dosya: {img_path} ({exc})")

        rng.shuffle(valid_images)
        n_total = len(valid_images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train": valid_images[:n_train],
            "val": valid_images[n_train : n_train + n_val],
            "test": valid_images[n_train + n_val :],
        }

        cls_counts = {}
        for split_name, files in splits.items():
            out_dir = SPLIT_DIR / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for src in files:
                dst = out_dir / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
            cls_counts[split_name] = len(files)
            summary["totals"][split_name] += len(files)

        cls_counts["total"] = n_total
        cls_counts["tr_name"] = CLASS_NAMES_TR[cls]
        summary["classes"][cls] = cls_counts
        summary["totals"]["all"] += n_total
        print(
            f"      - {CLASS_NAMES_TR[cls]:12s} ({cls:10s}): "
            f"Toplam={n_total:4d} | Train={cls_counts['train']:3d} | "
            f"Val={cls_counts['val']:3d} | Test (Görmediği)={cls_counts['test']:3d}"
        )

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\nVeri hazırlığı tamamlandı! Toplam {summary['totals']['all']} gerçek bitki görüntüsü "
        f"(Train: {summary['totals']['train']}, Val: {summary['totals']['val']}, "
        f"Hiç Görülmemiş Test: {summary['totals']['test']})."
    )
    return summary


if __name__ == "__main__":
    download_dataset()
    create_stratified_splits()

