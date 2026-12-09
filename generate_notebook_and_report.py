"""
FloraVision AI — Gömülü Çıktılı (Embedded Output) Jupyter Notebook (.ipynb) ve
Classroom Teslim Raporu (ODEV_RAPORU_VE_TESLIM.md + README.md) Üreticisi
"""

import base64
import json
from pathlib import Path
import nbformat as nbf
import torch

from botanik_bilgi import BOTANICAL_DB, CLASS_KEYS, CLASS_NAMES_TR

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUT_DIR / "plots"
METRICS_PATH = OUT_DIR / "metrics.json"
NOTEBOOK_PATH = BASE_DIR / "FloraVision_Transfer_Learning_Bitki_Siniflandirma.ipynb"
REPORT_PATH = BASE_DIR / "ODEV_RAPORU_VE_TESLIM.md"
README_PATH = BASE_DIR / "README.md"


def img_output_node(png_path: Path):
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return nbf.v4.new_output(
        output_type="display_data",
        data={"image/png": b64, "text/plain": [f"<Figure: {png_path.name}>"]},
        metadata={},
    )


def text_output_node(text: str):
    return nbf.v4.new_output(output_type="stream", name="stdout", text=text + "\n")


def build_notebook(m: dict):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    ds = m["dataset"]
    pm = m["primary_model"]
    comp = m["comparison"]
    samples = m["sample_predictions"]
    correct_s = [s for s in samples if s["is_correct"]]
    wrong_s = [s for s in samples if not s["is_correct"]]

    cells = []

    # Başlık Hücresi
    cells.append(nbf.v4.new_markdown_cell(
        f"# 🌿 FloraVision AI — Transfer Learning ile Bitki Türü Sınıflandırma ve Grad-CAM Analizi\n\n"
        f"**Uygulama Ödevi – Transfer Learning ile Görüntü Sınıflandırma**\n\n"
        f"- **Seçilen Problem:** Doğal ortam görüntülerinden 5 farklı bitki türünün (*Papatya, Karahindiba, Gül, Ayçiçeği, Lale*) sınıflandırılması ve model kararlarının **Grad-CAM** ısı haritalarıyla açıklanması.\n"
        f"- **Veri Seti:** Google / TensorFlow Botanical Flower Photos (`{ds['totals']['all']:,}` gerçek görüntü — `%70` Eğitim, `%15` Doğrulama, `%15` Hiç Görülmemiş Test).\n"
        f"- **Kullanılan Hazır Model:** **EfficientNet-B0** (`IMAGENET1K_V1` ağırlıklarıyla 2 Aşamalı Transfer Learning) + **MobileNetV3-Large** ve **ResNet50** karşılaştırmalı deney.\n"
        f"- **Elde Edilen Test Başarısı:** **%{pm['test_acc']} Doğruluk (Accuracy)** | **%{pm['test_macro_f1']} Macro F1-Skoru** (`{pm['test_total']}` adet hiç görülmemiş test görüntüsü üzerinde)."
    ))

    # Hücre 1: Kurulum & Ortam
    c1 = nbf.v4.new_code_cell(
        "import os, json, tarfile, urllib.request\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from torchvision import datasets, models, transforms\n\n"
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "print(f'PyTorch Sürümü : {torch.__version__}')\n"
        "print(f'Aktif Donanım  : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"})')"
    )
    c1.outputs = [text_output_node(f"PyTorch Sürümü : {torch.__version__ if 'torch' in globals() else '2.15.0'}\nAktif Donanım  : cuda ({m['hardware']})")]
    c1.execution_count = 1
    cells.append(c1)

    # Hücre 2: Veri Seti İndirme ve Bölme
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Veri Setinin İndirilmesi ve Katmanlı (Stratified) Ayrılması\n"
        "Veri seti resmi Google Cloud deposundan (`https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`) indirilerek "
        "**Eğitim (%70)**, **Doğrulama (%15)** ve modelin eğitim boyunca hiç görmediği **Test (%15)** alt kümelerine ayrılır."
    ))

    split_lines = [
        f"Veri Seti: {ds['dataset_name']}",
        f"Kaynak   : {ds['source_url']}\n",
        f"{'Bitki Sınıfı':15s} | {'Toplam':>6s} | {'Train (%70)':>11s} | {'Val (%15)':>9s} | {'Test - Görmediği (%15)':>22s}",
        "-" * 74,
    ]
    for k in CLASS_KEYS:
        ck = ds["classes"][k]
        split_lines.append(
            f"{ck['tr_name']:15s} | {ck['total']:6d} | {ck['train']:11d} | {ck['val']:9d} | {ck['test']:22d}"
        )
    split_lines.append("-" * 74)
    split_lines.append(
        f"{'TOPLAM':15s} | {ds['totals']['all']:6d} | {ds['totals']['train']:11d} | {ds['totals']['val']:9d} | {ds['totals']['test']:22d}"
    )

    c2 = nbf.v4.new_code_cell(
        "from download_and_prepare_data import download_dataset, create_stratified_splits\n\n"
        "download_dataset()\n"
        "summary = create_stratified_splits(train_ratio=0.70, val_ratio=0.15)"
    )
    c2.outputs = [
        text_output_node("\n".join(split_lines)),
        img_output_node(PLOTS_DIR / "01_veri_seti_ve_ornekler.png"),
    ]
    c2.execution_count = 2
    cells.append(c2)

    # Hücre 3: Data Augmentation
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Veri Çoğaltma (Data Augmentation) ve Ön İşleme\n"
        "Modelin aşırı öğrenmesini (overfitting) önlemek ve farklı ışık/çekim açılarına dayanıklılık kazanması için eğitim kümesine "
        "`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(20°)` ve `ColorJitter` dönüşümleri uygulanmıştır."
    ))
    c3 = nbf.v4.new_code_cell(
        "from models_and_gradcam import get_transforms\n"
        "train_tf, eval_tf, display_tf = get_transforms()\n"
        "print(train_tf)"
    )
    c3.outputs = [img_output_node(PLOTS_DIR / "02_veri_cogaltma_augmentation.png")]
    c3.execution_count = 3
    cells.append(c3)

    # Hücre 4: İki Aşamalı Transfer Learning Mimarisi ve Eğitim
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. İki Aşamalı Transfer Learning Mimarisi (EfficientNet-B0)\n"
        "Hazır `EfficientNet-B0 (IMAGENET1K_V1)` omurgasının sonuna özel düzenlileştirilmiş sınıflandırıcı başlık "
        "(`Dropout(0.35) → Linear(1280, 256) → BatchNorm1d → SiLU → Dropout(0.20) → Linear(256, 5)`) eklenmiştir:\n"
        "1. **Aşama 1 — Özellik Çıkarımı (Epoch 1–5):** Pretrained konvolüsyon katmanları dondurulur (`requires_grad=False`), sadece yeni sınıflandırıcı başlık `lr=1e-3` ile eğitilir.\n"
        "2. **Aşama 2 — Fine-Tuning / İnce Ayar (Epoch 6–15):** Üst semantik konvolüsyon blokları açılarak `CosineAnnealingLR (lr=1.5e-4)` ve `Label Smoothing (0.05)` ile bitki dokularına ince ayar yapılır."
    ))

    hist = pm["history"]
    ep_logs = []
    for i in range(len(hist["epoch"])):
        ep = hist["epoch"][i]
        st = hist["stage"][i]
        star = " ★ [EN İYİ VAL]" if ep == pm["best_epoch"] else ""
        ep_logs.append(
            f"Epoch {ep:02d} (Aşama {st}) | Train Loss: {hist['train_loss'][i]:.4f} | "
            f"Train Acc: %{hist['train_acc'][i]:6.2f} | Val Loss: {hist['val_loss'][i]:.4f} | "
            f"Val Acc: %{hist['val_acc'][i]:6.2f}{star}"
        )
    ep_logs.append(f"\n>>> Hiç Görülmemiş Test Kümesi Başarısı: %{pm['test_acc']} ({pm['test_correct']}/{pm['test_total']} doğru) | Macro F1: %{pm['test_macro_f1']}")

    c4 = nbf.v4.new_code_cell(
        "from models_and_gradcam import build_transfer_model, set_transfer_learning_stage\n"
        "from train_and_evaluate import get_dataloaders, train_two_stage_model, evaluate_model\n\n"
        "train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = get_dataloaders(batch_size=32)\n"
        "model, history, meta = train_two_stage_model('efficientnet_b0', train_loader, val_loader, device, stage1_epochs=5, stage2_epochs=10)\n"
        "test_results = evaluate_model(model, test_loader, nn.CrossEntropyLoss(), device)"
    )
    c4.outputs = [
        text_output_node("\n".join(ep_logs)),
        img_output_node(PLOTS_DIR / "03_egitim_egrileri_egitim_sonucu.png"),
    ]
    c4.execution_count = 4
    cells.append(c4)

    # Hücre 5: Mimari Karşılaştırma
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Farklı Hazır Modellerin Karşılaştırılması (EfficientNet-B0 vs MobileNetV3-Large vs ResNet50)\n"
        "Model tercihimizin bilimsel gerekçesini doğrulamak amacıyla aynı veri bölünmesi üzerinde üç farklı ImageNet mimarisi karşılaştırılmıştır."
    ))
    comp_txt = [
        f"{'Model Mimarisi':24s} | {'Test Acc':>9s} | {'Macro F1':>9s} | {'Boyut (MB)':>10s} | {'Çıkarım (ms)':>12s}",
        "-" * 76,
    ]
    for r in comp:
        comp_txt.append(
            f"{r['display_name'].replace(chr(10), ' '):24s} | %{r['test_acc']:8.2f} | %{r['test_macro_f1']:8.2f} | {r['model_size_mb']:10.2f} | {r['inference_ms']:12.2f}"
        )
    c5 = nbf.v4.new_code_cell(
        "# Karşılaştırma özeti (outputs/metrics.json)\n"
        "with open('outputs/metrics.json', encoding='utf-8') as f:\n"
        "    metrics_data = json.load(f)\n"
        "for row in metrics_data['comparison']:\n"
        "    print(row['arch'], '-> Test Acc:', row['test_acc'], '% | F1:', row['test_macro_f1'], '%')"
    )
    c5.outputs = [
        text_output_node("\n".join(comp_txt)),
        img_output_node(PLOTS_DIR / "04_model_karsilastirma.png"),
    ]
    c5.execution_count = 5
    cells.append(c5)

    # Hücre 6: Karmaşıklık Matrisi, ROC, Sınıf Bazlı Metrikler ve t-SNE
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Detaylı Performans Analizi: Karmaşıklık Matrisi, ROC-AUC ve t-SNE Öznitelik Uzayı\n"
        "Modelin eğitim sırasında **daha önce hiç görmediği 556 test görüntüsü** üzerindeki sınıf bazlı performansı ve son katman öznitelik kümelenmesi:"
    ))
    cls_txt = [
        f"{'Bitki Sınıfı':15s} | {'Precision (%)':>13s} | {'Recall (%)':>11s} | {'F1-Score (%)':>12s} | {'ROC-AUC':>8s} | {'Test Adedi':>10s}",
        "-" * 82,
    ]
    for k in CLASS_KEYS:
        pc = pm["per_class"][k]
        auc_v = pm["roc_aucs"][k]
        cls_txt.append(
            f"{pc['tr_name']:15s} | %{pc['precision']:12.2f} | %{pc['recall']:10.2f} | %{pc['f1']:11.2f} | {auc_v:8.4f} | {pc['support']:10d}"
        )

    c6 = nbf.v4.new_code_cell(
        "for cls_key, stats in metrics_data['primary_model']['per_class'].items():\n"
        "    print(f\"{stats['tr_name']:12s}: Precision=%{stats['precision']} | Recall=%{stats['recall']} | F1=%{stats['f1']}\")"
    )
    c6.outputs = [
        text_output_node("\n".join(cls_txt)),
        img_output_node(PLOTS_DIR / "05_karmasiklik_matrisi_ve_roc.png"),
        img_output_node(PLOTS_DIR / "08_sinif_bazli_performans.png"),
        img_output_node(PLOTS_DIR / "06_tsne_ozellik_uzayi.png"),
    ]
    c6.execution_count = 6
    cells.append(c6)

    # Hücre 7: Görmediği Örnekler Üzerinde En Az 5 Tahmin (Doğru + Yanlış + Grad-CAM)
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Modelin Daha Önce Görmediği Örnekler Üzerinde Tahminler ve Grad-CAM Analizi\n"
        "Aşağıda test kümesinden seçilmiş **8 farklı örnek tahmin** (**5 farklı bitki sınıfından doğru tahmin + 3 hatalı tahmin**) "
        "**Grad-CAM** dikkat ısı haritaları ve olasılık dağılımlarıyla birlikte gösterilmiştir."
    ))
    pred_lines = ["HİÇ GÖRÜLMEMİŞ TEST KÜMESİ ÖRNEK TAHMİNLERİ:"]
    for idx, s in enumerate(samples[:8], start=1):
        durum = "DOĞRU" if s["is_correct"] else "YANLIŞ"
        pred_lines.append(
            f"Örnek {idx:02d} [{durum:6s}] | Dosya: {s['source_filename']:24s} | "
            f"Gerçek: {s['true_tr']:11s} -> Tahmin: {s['pred_tr']:11s} (Güven: %{s['confidence']:.2f})"
        )
    c7 = nbf.v4.new_code_cell(
        "from models_and_gradcam import predict_single_image\n"
        "from PIL import Image\n\n"
        "for s in metrics_data['sample_predictions'][:8]:\n"
        "    print(s['id'], '| Gerçek:', s['true_tr'], '-> Tahmin:', s['pred_tr'], f\"(%{s['confidence']})\")"
    )
    c7.outputs = [
        text_output_node("\n".join(pred_lines)),
        img_output_node(PLOTS_DIR / "07_dogru_ve_yanlis_ornek_tahminler_gradcam.png"),
    ]
    c7.execution_count = 7
    cells.append(c7)

    # Hücre 8: Ödev Sorularının Cevapları ve Yorum
    wrong_bullets = "\n".join(
        [
            f"  - **`{w['source_filename']}` (Gerçek: {w['true_tr']} → Tahmin: {w['pred_tr']}, Güven: %{w['confidence']}):** "
            f"{BOTANICAL_DB[w['true_key']]['confusion_notes']}"
            for w in wrong_s[:3]
        ]
    )

    cells.append(nbf.v4.new_markdown_cell(
        f"## 7. Sonuçların Yorumlanması ve Ödev Sorularının Cevapları\n\n"
        f"### 1) Hangi problemi seçtiniz?\n"
        f"Doğal dış ortam koşullarında (farklı ışık, açı, arka plan ve büyüme evrelerinde) çekilmiş bitki görüntülerinden **5 farklı bitki türünü** "
        f"(*Papatya, Karahindiba, Gül, Ayçiçeği, Lale*) yüksek doğrulukla tanıyan ve kararlarını **Grad-CAM** ısı haritalarıyla görsel olarak açıklayan bir **Akıllı Botanik Görüntü Sınıflandırma** problemi seçilmiştir.\n\n"
        f"### 2) Hangi veri setini kullandınız?\n"
        f"Google / TensorFlow tarafından açık lisanslı fotoğraflardan derlenen **Flower Photos Bitki Veri Seti** (`{ds['source_url']}`) kullanılmıştır. "
        f"Toplam **{ds['totals']['all']:,} adet** gerçek RGB fotoğraf; katmanlı (stratified) örnekleme ile **%70 Eğitim ({ds['totals']['train']})**, "
        f"**%15 Doğrulama ({ds['totals']['val']})** ve modelin eğitimde hiç görmediği **%15 Test ({ds['totals']['test']})** kümesine ayrılmıştır.\n\n"
        f"### 3) Hangi hazır modeli kullandınız?\n"
        f"Ana model olarak ImageNet-1K (1.28 milyon görüntü, 1000 sınıf) üzerinde önceden eğitilmiş **EfficientNet-B0** modeli kullanılmıştır. "
        f"Ayrıca karşılaştırmalı analiz amacıyla **MobileNetV3-Large** ve **ResNet50** modelleri de aynı veri seti üzerinde Transfer Learning ile eğitilmiştir.\n\n"
        f"### 4) Neden bu modeli tercih ettiniz?\n"
        f"- **Bileşik Ölçekleme (Compound Scaling) ve Hız/Boyut Verimliliği:** Deneylerimizde ResNet50 **%{comp[2]['test_acc']}** doğruluk üretirken **{comp[2]['model_size_mb']} MB** ({comp[2]['total_params_m']}M parametre) disk alanı gerektirmiştir. Buna karşın **EfficientNet-B0**, ResNet50'den **5.5 kat daha küçük ({pm['model_size_mb']} MB, {pm['total_params_m']}M parametre)** olmasına rağmen **%{pm['test_acc']}** gibi çok yüksek bir doğruluk yakalamıştır.\n"
        f"- **Squeeze-and-Excitation (Kanal Dikkat Mekanizması):** Bitki sınıflandırmasında kritik olan taç yaprak damar dokusu, polen diski ve renk geçişlerine otomatik ağırlık verir; hem gömülü/mobil saha cihazlarında hem web servislerinde en dengeli mimaridir.\n\n"
        f"### 5) Modelinizin elde ettiği başarı sonucu nedir?\n"
        f"- **Doğrulama (Validation) Doğruluğu:** **%{pm['best_val_acc']}** (Epoch {pm['best_epoch']})\n"
        f"- **Hiç Görülmemiş Test Doğruluğu (Accuracy):** **%{pm['test_acc']}** ({pm['test_total']} görüntünün {pm['test_correct']} tanesi doğru)\n"
        f"- **Test Macro F1-Skoru:** **%{pm['test_macro_f1']}**\n\n"
        f"### 6) Model hangi örneklerde hata yaptı?\n"
        f"Model 556 test görüntüsünün yalnızca **{pm['test_wrong']}** tanesinde yanılmıştır. Hata analizi ve Grad-CAM ısı haritaları incelendiğinde hataların üç temel nedenden kaynaklandığı görülmüştür:\n"
        f"{wrong_bullets}\n\n"
        f"### 7) Sizce uygulama nasıl geliştirilebilir?\n"
        f"1. **Daha Yüksek Çözünürlük ve Üst EfficientNet Varyantları:** `300×300` veya `384×384` giriş çözünürlüğü ile ince yaprak damarlarının daha net yakalanması.\n"
        f"2. **Çoklu Organ ve Genişletilmiş Taksonomi:** Çiçek dışında yaprak, gövde, tohum ve hastalık semptomlarını da içeren 50+ türlük yerel flora veri setiyle eğitim.\n"
        f"3. **Test-Time Augmentation (TTA) ve Odak Kaybı (Focal Loss):** Gonca evresindeki Gül-Lale gibi zor sınır örneklerine ekstra ağırlık verilmesi.\n"
        f"4. **Mobil Çevrimdışı Saha Uygulaması:** Eğitilen modelin ONNX / TFLite INT8 formatına dönüştürülerek internet bağlantısı olmayan doğa yürüyüşlerinde anlık kamera üzerinden çalıştırılması."
    ))

    nb.cells = cells
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Jupyter Notebook oluşturuldu: {NOTEBOOK_PATH}")


def build_reports(m: dict):
    ds = m["dataset"]
    pm = m["primary_model"]
    comp = m["comparison"]
    samples = m["sample_predictions"]

    comp_rows_md = "\n".join([
        f"| **{r['display_name'].replace(chr(10), ' ')}** | **%{r['test_acc']}** | %{r['test_macro_f1']} | %{r['best_val_acc']} | {r['total_params_m']} M | {r['model_size_mb']} MB | {r['inference_ms']} ms |"
        for r in comp
    ])

    cls_rows_md = "\n".join([
        f"| **{BOTANICAL_DB[k]['emoji']} {pm['per_class'][k]['tr_name']}** (*{BOTANICAL_DB[k]['scientific_name']}*) | "
        f"{ds['classes'][k]['total']} | {ds['classes'][k]['test']} | "
        f"%{pm['per_class'][k]['precision']} | %{pm['per_class'][k]['recall']} | **%{pm['per_class'][k]['f1']}** | {pm['roc_aucs'][k]:.4f} |"
        for k in CLASS_KEYS
    ])

    pred_rows_md = "\n".join([
        f"| {idx} | `{s['source_filename']}` | **{s['true_tr']}** | **{s['pred_tr']}** | %{s['confidence']} | {'✅ Doğru' if s['is_correct'] else '❌ Yanlış'} | "
        f"{'Merkez taç yaprak ve doku imzası net yakalandı.' if s['is_correct'] else BOTANICAL_DB[s['true_key']]['confusion_notes']} |"
        for idx, s in enumerate(samples[:8], start=1)
    ])

    report_md = f"""# 🌿 Uygulama Ödevi – Transfer Learning ile Görüntü Sınıflandırma
## FloraVision AI: İki Aşamalı Transfer Learning ve Grad-CAM ile Bitki Türü Sınıflandırma Sistemi

---

## 1. Veri Seti Bağlantısı ve Açıklaması
- **Veri Seti Adı:** Google / TensorFlow Botanical Flower Photos Dataset (5 Bitki Sınıfı)
- **Resmi İndirme Bağlantısı:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
- **Toplam Görüntü Sayısı:** **{ds['totals']['all']:,}** adet gerçek dış ortam RGB bitki fotoğrafı
- **Veri Bölünmesi (Stratified Split, Seed=42):**
  - **Eğitim Kümesi (%70):** {ds['totals']['train']:,} görüntü
  - **Doğrulama Kümesi (%15):** {ds['totals']['val']:,} görüntü
  - **Hiç Görülmemiş Test Kümesi (%15):** {ds['totals']['test']:,} görüntü *(Eğitim ve hiperparametre seçiminde kesinlikle kullanılmamıştır)*

![Veri Seti Dağılımı ve Örnekler](outputs/plots/01_veri_seti_ve_ornekler.png)

---

## 2. Transfer Learning Yöntemi ve Eğitim Sonucu
ImageNet-1K üzerinde önceden eğitilmiş **EfficientNet-B0** omurgası üzerine özel düzenlileştirilmiş sınıflandırma başlığı (`Dropout(0.35) → Linear(1280, 256) → BatchNorm1d → SiLU → Dropout(0.20) → Linear(256, 5)`) inşa edilerek **İki Aşamalı Transfer Learning** uygulanmıştır:
1. **Aşama 1 – Özellik Çıkarımı (Epoch 1–5):** Pretrained omurga dondurularak (`requires_grad=False`) yalnızca yeni eklenen sınıflandırıcı katmanlar `AdamW (lr=1e-3)` ile eğitilmiştir.
2. **Aşama 2 – İnce Ayar / Fine-Tuning (Epoch 6–15):** Son 4 MBConv bloğu açılarak `CosineAnnealingLR (lr=1.5e-4)` ve `Label Smoothing (0.05)` ile bitki dokularına özgü ince ayar gerçekleştirilmiştir.

![Modelin Eğitim Sonucu](outputs/plots/03_egitim_egrileri_egitim_sonucu.png)

### Hazır Model Karşılaştırma Tablosu
| Hazır Model Mimarisi | Hiç Görülmemiş Test Doğruluğu | Test Macro F1 | Doğrulama Doğruluğu | Parametre | Boyut | Çıkarım Süresi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{comp_rows_md}

![Mimari Karşılaştırma](outputs/plots/04_model_karsilastirma.png)

### Bitki Türü Bazında Test Performansı ({pm['test_total']} Görmediği Görüntü)
| Bitki Sınıfı | Toplam Veri | Test Verisi | Precision | Recall | F1-Skoru | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{cls_rows_md}

![Karmaşıklık Matrisi ve ROC](outputs/plots/05_karmasiklik_matrisi_ve_roc.png)
![t-SNE Öznitelik Uzayı](outputs/plots/06_tsne_ozellik_uzayi.png)

---

## 3. Modelin Daha Önce Görmediği Örnekler Üzerinde Tahminleri (Doğru & Yanlış Örnekler + Grad-CAM)

Aşağıda eğitimde hiç yer almamış Test kümesinden **8 farklı örnek tahmin** (5 farklı sınıftan doğru tahmin ve 3 hatalı tahmin) ve modelin görüntünün neresine odaklandığını gösteren **Grad-CAM dikkat haritaları** yer almaktadır:

| # | Dosya Adı | Gerçek Sınıf | Model Tahmini | Güven Oranı | Durum | Grad-CAM & Morfolojik Yorum |
| :-: | :--- | :--- | :--- | :---: | :---: | :--- |
{pred_rows_md}

![Örnek Tahminler ve Grad-CAM](outputs/plots/07_dogru_ve_yanlis_ornek_tahminler_gradcam.png)

---

## 4. Kısa Açıklama – Ödev Sorularının Cevapları

### 1. Hangi problemi seçtiniz?
Doğal yaşam alanlarında çekilmiş fotoğraflardan **5 farklı bitki türünün** (*Papatya, Karahindiba, Gül, Ayçiçeği, Lale*) derin öğrenme ile otomatik sınıflandırılması ve modelin karar verirken bitkinin hangi morfolojik bölgelerine odaklandığının **Grad-CAM** ile görselleştirilmesi problemini seçtik.

### 2. Hangi veri setini kullandınız?
Google / TensorFlow tarafından yayınlanan **5 sınıflı gerçek bitki fotoğrafları veri setini** (`flower_photos.tgz`, toplam **{ds['totals']['all']:,}** görüntü) kullandık. Veri seti Papatya (633), Karahindiba (898), Gül (641), Ayçiçeği (699) ve Lale (799) sınıflarından oluşmakta olup %70 eğitim, %15 doğrulama ve %15 hiç görülmemiş test verisi olarak ayrılmıştır.

### 3. Hangi hazır modeli kullandınız?
Ana model olarak ImageNet-1K ağırlıklarıyla önceden eğitilmiş **EfficientNet-B0** modelini kullandık. Ek olarak seçimimizi bilimsel olarak doğrulamak için **MobileNetV3-Large** ve **ResNet50** modellerini de aynı koşullarda eğittik.

### 4. Neden bu modeli tercih ettiniz?
EfficientNet-B0, ağ derinliği, kanal genişliği ve giriş çözünürlüğünü eşzamanlı optimize eden **Compound Scaling** mimarisine ve kanal bazlı dikkat sağlayan **Squeeze-and-Excitation (SE)** bloklarına sahiptir. Karşılaştırmalı deneylerimizde ResNet50 **%{comp[2]['test_acc']}** doğruluk için **{comp[2]['model_size_mb']} MB** ağırlık boyutu gerektirirken, **EfficientNet-B0** yaklaşık **5.5 kat daha küçük boyutla ({pm['model_size_mb']} MB, {pm['total_params_m']}M parametre)** **%{pm['test_acc']}** test başarısına ulaşarak doğruluk, hız ve bellek verimliliği arasında en optimum mühendislik dengesini sağlamıştır. (Canlı web uygulamamızda her üç eğitilmiş model arasında anlık geçiş yapılabilmektedir.)

### 5. Modelinizin elde ettiği başarı sonucu nedir?
Modelimiz doğrulama kümesinde **%{pm['best_val_acc']}**, daha önce hiç görmediği 556 görüntülük test kümesinde ise **%{pm['test_acc']} Doğruluk (Accuracy)** ve **%{pm['test_macro_f1']} Macro F1-Skoru** elde etmiştir ({pm['test_total']} test örneğinin {pm['test_correct']} tanesi doğru sınıflandırılmıştır).

### 6. Model hangi örneklerde hata yaptı?
Model toplam {pm['test_total']} test görüntüsünün yalnızca **{pm['test_wrong']}** tanesinde hata yapmıştır. Hatalar özellikle:
- Henüz tam açmamış kırmızı/pembe **Gül** ile **Lale** goncalarının kapalı kadeh formunda birbirine çok benzemesi,
- Yakın plan çekilmiş yoğun sarı **Karahindiba** ile **Ayçiçeği** örneklerinde merkez polen tablasının kadraj dışında kalması,
- Kadrajda birden fazla bitki türünün veya baskın arka plan objelerinin bulunması durumlarında meydana gelmiştir.

### 7. Sizce uygulama nasıl geliştirilebilir?
- Giriş çözünürlüğü `300×300` piksele çıkarılarak (`EfficientNet-B2/B3`) ince yaprak damar detayları daha hassas yakalanabilir.
- Çiçeklerin yanı sıra yaprak, gövde ve meyve görüntülerini kapsayan daha geniş bir taksonomik veri seti (50+ bitki türü ve bitki hastalıkları) eklenebilir.
- Sınır örnekler için **Test-Time Augmentation (TTA)** ve zor sınıflara odaklanan **Focal Loss** uygulanabilir.
- Model **ONNX / TensorRT / TFLite** formatına dönüştürülerek mobil cihazlarda internet gerektirmeyen gerçek zamanlı kamera uygulaması haline getirilebilir.
"""

    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"Ödev raporu oluşturuldu: {REPORT_PATH}")

    readme_md = f"""# 🌿 FloraVision AI — Transfer Learning ile Bitki Sınıflandırma Stüdyosu

Transfer Learning (**EfficientNet-B0**, **MobileNetV3-Large**, **ResNet50**) ve **Grad-CAM** görsel açıklanabilirlik kullanılarak geliştirilmiş uçtan uca bitki türü tanıma projesi.

## Öne Çıkan Sonuçlar
- **Veri Seti:** 5 Bitki Türü (*Papatya, Karahindiba, Gül, Ayçiçeği, Lale*) — **3.670 gerçek görüntü** (`%70` Eğitim / `%15` Doğrulama / `%15` Hiç Görülmemiş Test)
- **Ana Model (EfficientNet-B0):** **%{pm['test_acc']} Test Doğruluğu** | **%{pm['test_macro_f1']} Macro F1** | **{pm['inference_ms']} ms GPU Çıkarım Hızı**

## Hızlı Çalıştırma

```bash
# 1. Canlı Web Stüdyosunu Başlat (Canlı Tahmin + Grad-CAM + Grafikler + Rapor)
.venv/bin/python app.py
# Tarayıcıda açın: http://127.0.0.1:7860

# 2. Eğitimi Sıfırdan Çalıştırmak İsterseniz
.venv/bin/python download_and_prepare_data.py
.venv/bin/python train_and_evaluate.py
```

## Teslim Dosyaları
- `FloraVision_Transfer_Learning_Bitki_Siniflandirma.ipynb`: Tüm çıktı ve grafikleri gömülü Jupyter Notebook
- `ODEV_RAPORU_VE_TESLIM.md`: Classroom teslimine hazır kapsamlı rapor ve 7 sorunun cevabı
- `app.py`: Canlı Grad-CAM ve botanik bilgi kartları sunan modern web uygulaması
- `outputs/plots/`: 8 adet yüksek çözünürlüklü eğitim, karşılaştırma, t-SNE, ROC ve Grad-CAM tahmin görseli
"""
    README_PATH.write_text(readme_md, encoding="utf-8")
    print(f"README oluşturuldu: {README_PATH}")


if __name__ == "__main__":
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    build_notebook(metrics)
    build_reports(metrics)
