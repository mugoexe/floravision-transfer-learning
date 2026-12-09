<div align="center">

# 🌿 FloraVision AI
### İki Aşamalı Transfer Learning & Grad-CAM Görsel Açıklanabilirlik ile Akıllı Bitki Türü Sınıflandırma Stüdyosu

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Transfer_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live_Grad--CAM_Studio-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Test Accuracy](https://img.shields.io/badge/Test_Accuracy-93.71%25_%7C_96.22%25-10B981?style=for-the-badge)](#3-deneysel-sonu%C3%A7lar-ve-mimari-kar%C5%9F%C4%B1la%C5%9Ft%C4%B1rma)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)
[![Open In Colab](https://img.shields.io/badge/Colab-Notebook'u_A%C3%A7-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/mugoexe/floravision-transfer-learning/blob/main/FloraVision_Transfer_Learning_Bitki_Siniflandirma.ipynb)

**Doğal ortam koşullarında çekilmiş 3.670 gerçek bitki fotoğrafı üzerinde ImageNet-1K ön-eğitimli derin öğrenme mimarilerinin (`EfficientNet-B0`, `MobileNetV3-Large`, `ResNet50`) iki aşamalı Transfer Learning ile eğitilmesi, `Grad-CAM` dikkat ısı haritalarıyla görsel olarak açıklanması ve canlı web arayüzüyle sunulması.**

[📓 **Çalıştırılmış Jupyter Notebook'u İncele**](FloraVision_Transfer_Learning_Bitki_Siniflandirma.ipynb) · [📄 **Ödev Teslim Raporu & 7 Soru-Cevap**](ODEV_RAPORU_VE_TESLIM.md) · [🚀 **Hızlı Kurulum**](#5-h%C4%B1zl%C4%B1-kurulum-ve-%C3%A7al%C4%B1%C5%9Ft%C4%B1rma)

</div>

---

## 📌 Öne Çıkan Özellikler

- **İki Aşamalı Transfer Learning (Two-Stage Fine-Tuning):**
  - **Aşama 1 (Özellik Çıkarımı):** ImageNet-1K konvolüsyonel omurgası dondurularak (`requires_grad=False`) özel düzenlileştirilmiş sınıflandırıcı başlık (`Dropout → Linear → BatchNorm1d → SiLU → Linear`) eğitilir.
  - **Aşama 2 (İnce Ayar / Fine-Tuning):** Üst seviye semantik bloklar açılarak `CosineAnnealingLR` ve `Label Smoothing (0.05)` ile bitki taç yaprak/polen dokularına özgü ince ayar yapılır.
- **3 Farklı Pretrained Mimari Karşılaştırması:** Aynı katmanlı veri bölünmesi üzerinde **EfficientNet-B0**, **MobileNetV3-Large** ve **ResNet50** eğitilerek doğruluk, model boyutu (MB) ve çıkarım gecikmesi (ms) eksenlerinde karşılaştırılmıştır.
- **Grad-CAM ile Görsel Açıklanabilirlik (Explainable AI):** Modelin hem doğru hem de hatalı tahminlerde görüntünün hangi morfolojik bölgesine odaklandığı ısı haritalarıyla görselleştirilir.
- **Klonla & Anında Çalıştır Web Stüdyosu (`app.py`):** Eğitilmiş `EfficientNet-B0` (16.8 MB) ve `MobileNetV3-Large` (12.5 MB) ağırlıkları repoya dahildir; veri setini indirmeden bile canlı web arayüzü anında ayağa kalkar!

---

## 1. Hiç Görülmemiş Test Örnekleri Üzerinde Tahminler ve Grad-CAM Analizi

![Örnek Tahminler ve Grad-CAM](outputs/plots/07_dogru_ve_yanlis_ornek_tahminler_gradcam.png)

---

## 2. Sistem Mimarisi ve Veri Seti

```mermaid
flowchart LR
    A["3.670 Gerçek Bitki Görseli\n(5 Sınıf: Papatya, Karahindiba,\nGül, Ayçiçeği, Lale)"] --> B["Katmanlı Bölme (Seed=42)\n%70 Train (2.567)\n%15 Val (547)\n%15 Görmediği Test (556)"]
    B --> C["Veri Çoğaltma\nRandomResizedCrop • Flip\nRotation(20°) • ColorJitter"]
    C --> D["Aşama 1: Frozen Backbone\nSınıflandırıcı Başlık Eğitimi\n(5 Epoch, lr=1e-3)"]
    D --> E["Aşama 2: Fine-Tuning\nÜst Bloklar Açık • Cosine LR\n(10 Epoch, lr=1.5e-4)"]
    E --> F["Canlı FastAPI Stüdyosu\nGrad-CAM Isı Haritası &\nBotanik Bilgi Kartları"]
```

- **Veri Seti Kaynağı:** [Google / TensorFlow Flower Photos (`flower_photos.tgz`)](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)

![Veri Seti Dağılımı ve Sınıf Örnekleri](outputs/plots/01_veri_seti_ve_ornekler.png)

---

## 3. Deneysel Sonuçlar ve Mimari Karşılaştırma

![EfficientNet-B0 Eğitim ve Doğrulama Eğrileri](outputs/plots/03_egitim_egrileri_egitim_sonucu.png)

### Pretrained Model Karşılaştırma Tablosu *(556 Hiç Görülmemiş Test Görseli)*

| Hazır Model Mimarisi | Hiç Görülmemiş Test Doğruluğu | Test Macro F1 | Doğrulama Doğruluğu | Parametre | Boyut | GPU Çıkarım Hızı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0 (Ana Model — Verimlilik Dengesi)** | **%93.71** | **%93.39** | %93.78 | **4.34 M** | **16.83 MB** | 4.89 ms |
| **MobileNetV3-Large (Hafif Mobil Model)** | **%93.53** | **%93.42** | %94.15 | **3.22 M** | **12.48 MB** | 4.18 ms |
| **ResNet50 (Yüksek Kapasiteli Referans)** | **%96.22** | **%96.09** | %95.25 | 24.03 M | 91.99 MB | 4.05 ms |

![Mimari Karşılaştırma](outputs/plots/04_model_karsilastirma.png)

### Bitki Türü Bazında Test Performansı (`EfficientNet-B0`)

| Bitki Sınıfı | Bilimsel Adı | Test Örneği | Precision | Recall | F1-Skoru | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 🌼 **Papatya** | *Bellis perennis* | 96 | %91.26 | %97.92 | **%94.47** | 0.9982 |
| 🌾 **Karahindiba** | *Taraxacum officinale* | 136 | %97.74 | %95.59 | **%96.65** | 0.9980 |
| 🌹 **Gül** | *Rosa spp.* | 97 | %94.05 | %81.44 | **%87.29** | 0.9882 |
| 🌻 **Ayçiçeği** | *Helianthus annuus* | 106 | %92.92 | %99.06 | **%95.89** | 0.9995 |
| 🌷 **Lale** | *Tulipa spp.* | 121 | %91.87 | %93.39 | **%92.62** | 0.9849 |

---

## 4. Karmaşıklık Matrisi, ROC-AUC ve t-SNE Öznitelik Uzayı

![Karmaşıklık Matrisi ve ROC](outputs/plots/05_karmasiklik_matrisi_ve_roc.png)

![t-SNE Öznitelik Uzayı](outputs/plots/06_tsne_ozellik_uzayi.png)

---

## 5. Hızlı Kurulum ve Çalıştırma

### A) Repoyu Klonla ve Canlı Web Stüdyosunu Anında Başlat
Eğitilmiş `EfficientNet-B0` ve `MobileNetV3-Large` model ağırlıkları `outputs/models/` altında hazır geldiği için eğitim beklemeden canlı uygulamayı başlatabilirsiniz:

```bash
git clone https://github.com/mugoexe/floravision-transfer-learning.git
cd floravision-transfer-learning

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python app.py
```
Tarayıcınızda **http://127.0.0.1:7860** adresini açarak kendi bitki fotoğraflarınızı yükleyebilir ve canlı **Grad-CAM** dikkat haritasını inceleyebilirsiniz.

### B) Veri Setini İndirip Tüm Modelleri Sıfırdan Eğitmek İsterseniz

```bash
python download_and_prepare_data.py
python train_and_evaluate.py
python generate_notebook_and_report.py
```

---

## 6. Proje Dosya Yapısı

```text
├── FloraVision_Transfer_Learning_Bitki_Siniflandirma.ipynb  # Çıktıları ve grafikleri gömülü Jupyter Notebook
├── ODEV_RAPORU_VE_TESLIM.md                                 # 7 ödev sorusunun detaylı cevabı ve teslim raporu
├── app.py                                                   # Canlı FastAPI + Grad-CAM + Botanik Bilgi Web Stüdyosu
├── models_and_gradcam.py                                    # Pretrained mimariler ve Grad-CAM motoru
├── train_and_evaluate.py                                    # 2 aşamalı Transfer Learning eğitim & grafik boru hattı
├── download_and_prepare_data.py                             # Veri seti indirme ve katmanlı (%70/%15/%15) bölme
├── botanik_bilgi.py                                         # 5 bitki türü için taksonomi ve bakım bilgi tabanı
├── requirements.txt                                         # Python bağımlılıkları
└── outputs/
    ├── metrics.json                                         # Tüm deneysel metrikler ve örnek tahmin kayıtları
    ├── models/                                              # Eğitilmiş model ağırlıkları (.pt)
    ├── plots/                                               # 8 adet yüksek çözünürlüklü analiz grafiği
    └── samples/                                             # Görmediği test örnekleri ve Grad-CAM çıktıları
```

---

## 📄 Lisans
Bu proje [MIT Lisansı](LICENSE) altında açık kaynaklı olarak paylaşılmıştır.
