"""
FloraVision AI — Transfer Learning & Grad-CAM Destekli Akıllı Bitki Sınıflandırma Web Stüdyosu
Çalıştırmak için:
    .venv/bin/python app.py
Tarayıcıdan erişim:
    http://127.0.0.1:7860
"""

import base64
import io
import json
import os
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / ".torch_cache"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/floravision_mpl")

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from botanik_bilgi import BOTANICAL_DB, CLASS_KEYS, CLASS_NAMES_TR
from models_and_gradcam import build_transfer_model, predict_single_image

OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
METRICS_PATH = OUT_DIR / "metrics.json"
TEST_SPLIT_DIR = BASE_DIR / "data" / "split" / "test"

app = FastAPI(title="FloraVision AI — Transfer Learning Bitki Sınıflandırma")
app.mount("/outputs", StaticFiles(directory=str(OUT_DIR)), name="outputs")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE = {}


def get_loaded_model(arch: str = "efficientnet_b0"):
    if arch not in MODEL_CACHE:
        ckpt_path = MODELS_DIR / f"{arch}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Eğitilmiş model bulunamadı: {ckpt_path}")
        model = build_transfer_model(arch=arch, num_classes=len(CLASS_KEYS), pretrained=False)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE)
        model.eval()
        MODEL_CACHE[arch] = model
    return MODEL_CACHE[arch]


def pil_to_data_url(img: Image.Image, fmt="JPEG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def run_inference_payload(pil_img: Image.Image, arch: str = "efficientnet_b0", true_key: str | None = None, filename: str = "yuklenen_gorsel.jpg"):
    model = get_loaded_model(arch)
    res = predict_single_image(model, arch, pil_img, DEVICE)
    pred_idx = res["pred_idx"]
    pred_key = CLASS_KEYS[pred_idx]
    probs = res["probs"]

    prob_items = []
    for idx, k in enumerate(CLASS_KEYS):
        prob_items.append({
            "key": k,
            "tr_name": CLASS_NAMES_TR[k],
            "emoji": BOTANICAL_DB[k]["emoji"],
            "prob": round(probs[idx] * 100.0, 2),
            "color": BOTANICAL_DB[k]["badge_color"],
        })
    prob_items.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "filename": filename,
        "arch": arch,
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "inference_ms": res["inference_ms"],
        "pred_key": pred_key,
        "pred_tr": CLASS_NAMES_TR[pred_key],
        "confidence": round(probs[pred_idx] * 100.0, 2),
        "true_key": true_key,
        "true_tr": CLASS_NAMES_TR[true_key] if true_key in CLASS_NAMES_TR else None,
        "is_correct": (pred_key == true_key) if true_key else None,
        "probabilities": prob_items,
        "botanical_info": BOTANICAL_DB[pred_key],
        "orig_data_url": pil_to_data_url(res["cropped_pil"]),
        "gradcam_data_url": pil_to_data_url(res["overlay_pil"]),
    }


@app.get("/api/metrics")
def api_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json henüz oluşturulmadı.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["botanical_db"] = BOTANICAL_DB
    data["available_models"] = [
        arch for arch in ("efficientnet_b0", "resnet50", "mobilenet_v3_large")
        if (MODELS_DIR / f"{arch}_best.pt").exists()
    ]
    return JSONResponse(data)


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...), arch: str = "efficientnet_b0"):
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görüntü dosyası: {exc}")
    payload = run_inference_payload(pil_img, arch=arch, true_key=None, filename=file.filename or "yuklenen.jpg")
    return JSONResponse(payload)


@app.get("/api/predict-sample/{sample_id}")
def api_predict_sample(sample_id: str, arch: str = "efficientnet_b0"):
    if not (MODELS_DIR / f"{arch}_best.pt").exists():
        arch = "efficientnet_b0"
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    match = next((s for s in metrics["sample_predictions"] if s["id"] == sample_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Örnek bulunamadı.")
    img_path = BASE_DIR / match["rel_path"]
    if not img_path.exists():
        img_path = BASE_DIR / match["orig_sample_path"]
    with Image.open(img_path) as im:
        pil_img = im.convert("RGB")
    payload = run_inference_payload(pil_img, arch=arch, true_key=match["true_key"], filename=match["source_filename"])
    return JSONResponse(payload)


@app.get("/api/random-unseen")
def api_random_unseen(arch: str = "efficientnet_b0", cls: str | None = None):
    if not (MODELS_DIR / f"{arch}_best.pt").exists():
        arch = "efficientnet_b0"
    if TEST_SPLIT_DIR.exists():
        if cls and cls in CLASS_KEYS:
            candidates = list((TEST_SPLIT_DIR / cls).glob("*"))
            chosen_cls = cls
        else:
            chosen_cls = random.choice(CLASS_KEYS)
            candidates = list((TEST_SPLIT_DIR / chosen_cls).glob("*"))
        if candidates:
            chosen_path = random.choice(candidates)
            with Image.open(chosen_path) as im:
                pil_img = im.convert("RGB")
            return JSONResponse(run_inference_payload(pil_img, arch=arch, true_key=chosen_cls, filename=chosen_path.name))

    # Taze GitHub klonunda data/ henüz indirilmediyse paketlenmiş örneklerden seç
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    sample = random.choice(metrics["sample_predictions"])
    img_path = BASE_DIR / sample["orig_sample_path"]
    with Image.open(img_path) as im:
        pil_img = im.convert("RGB")
    return JSONResponse(run_inference_payload(pil_img, arch=arch, true_key=sample["true_key"], filename=sample["source_filename"]))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>FloraVision AI — Transfer Learning Bitki Sınıflandırma Stüdyosu</title>
<style>
  :root {
    --bg-0: #050e0b;
    --bg-1: #0b1c16;
    --bg-card: rgba(14, 33, 26, 0.78);
    --border: rgba(16, 185, 129, 0.22);
    --accent: #10b981;
    --accent-2: #34d399;
    --warn: #f59e0b;
    --danger: #f43f5e;
    --text: #ecfdf5;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at 15% 15%, #0d2b20 0%, #050e0b 55%, #030806 100%);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.55;
  }
  .container { max-width: 1380px; margin: 0 auto; padding: 24px 20px 64px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; padding: 22px 26px; border-radius: 20px;
    background: linear-gradient(135deg, rgba(16,185,129,0.16), rgba(6,78,59,0.22));
    border: 1px solid var(--border); backdrop-filter: blur(16px);
    box-shadow: 0 20px 50px rgba(0,0,0,0.45);
  }
  .brand { display: flex; align-items: center; gap: 15px; }
  .brand-icon {
    width: 54px; height: 54px; border-radius: 15px;
    background: linear-gradient(135deg, #10b981, #047857);
    display: grid; place-items: center; font-size: 28px;
    box-shadow: 0 8px 24px rgba(16,185,129,0.35);
  }
  .brand h1 { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; }
  .brand p { color: #a7f3d0; font-size: 0.9rem; opacity: 0.9; }
  .hw-pill {
    padding: 8px 15px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
    background: rgba(16,185,129,0.15); border: 1px solid rgba(52,211,153,0.35); color: #6ee7b7;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-top: 18px;
  }
  .kpi-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px;
    padding: 16px 20px; backdrop-filter: blur(12px);
  }
  .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi-val { font-size: 1.75rem; font-weight: 800; color: var(--accent-2); margin-top: 4px; }
  .kpi-sub { font-size: 0.8rem; color: #cbd5e1; margin-top: 2px; }

  .tabs { display: flex; flex-wrap: wrap; gap: 10px; margin: 24px 0 20px; }
  .tab-btn {
    padding: 11px 20px; border-radius: 12px; border: 1px solid var(--border);
    background: rgba(15, 34, 27, 0.7); color: #cbd5e1; font-weight: 600; font-size: 0.93rem;
    cursor: pointer; transition: all 0.2s;
  }
  .tab-btn:hover { border-color: var(--accent); color: #fff; }
  .tab-btn.active {
    background: linear-gradient(135deg, #10b981, #059669);
    color: #04130e; border-color: transparent; font-weight: 700;
    box-shadow: 0 8px 22px rgba(16,185,129,0.32);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: fadeIn 0.25s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

  .studio-grid { display: grid; grid-template-columns: 380px 1fr; gap: 20px; }
  @media (max-width: 1024px) { .studio-grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 18px;
    padding: 20px; backdrop-filter: blur(12px);
  }
  .panel-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 14px; display: flex; align-items: center; gap: 8px; color: #d1fae5; }

  .dropzone {
    border: 2px dashed rgba(52,211,153,0.45); border-radius: 14px; padding: 26px 16px;
    text-align: center; cursor: pointer; background: rgba(6, 78, 59, 0.16);
    transition: all 0.2s;
  }
  .dropzone:hover, .dropzone.drag { background: rgba(16, 185, 129, 0.22); border-color: #34d399; }
  .dropzone input { display: none; }

  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .btn {
    flex: 1; min-width: 140px; padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border);
    background: rgba(16,185,129,0.16); color: #a7f3d0; font-weight: 600; font-size: 0.85rem;
    cursor: pointer; transition: all 0.18s;
  }
  .btn:hover { background: rgba(16,185,129,0.3); color: #fff; }
  .btn-primary { background: linear-gradient(135deg, #10b981, #059669); color: #03120d; border: none; font-weight: 700; }
  .btn-primary:hover { filter: brightness(1.08); color: #03120d; }

  select.arch-select {
    width: 100%; padding: 10px 12px; border-radius: 10px; background: #071712;
    color: #ecfdf5; border: 1px solid var(--border); font-size: 0.9rem; margin-bottom: 12px;
  }

  .sample-thumbs {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px;
  }
  .thumb {
    position: relative; border-radius: 10px; overflow: hidden; cursor: pointer;
    border: 2px solid transparent; aspect-ratio: 1; transition: transform 0.15s;
  }
  .thumb:hover { transform: scale(1.04); }
  .thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .thumb.ok { border-color: rgba(16,185,129,0.7); }
  .thumb.err { border-color: rgba(244,63,94,0.85); }
  .thumb-tag {
    position: absolute; bottom: 0; inset-inline: 0; font-size: 0.65rem; font-weight: 700;
    text-align: center; padding: 2px 3px; background: rgba(0,0,0,0.72);
  }

  .vis-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 680px) { .vis-row { grid-template-columns: 1fr; } }
  .img-box {
    background: #06120e; border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; text-align: center; position: relative;
  }
  .img-box img { width: 100%; max-width: 310px; aspect-ratio: 1; object-fit: cover; border-radius: 10px; }
  .img-cap { font-size: 0.82rem; color: var(--muted); margin-top: 8px; font-weight: 600; }

  .blend-wrap { position: relative; width: 100%; max-width: 310px; margin: 0 auto; aspect-ratio: 1; }
  .blend-wrap img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; border-radius: 10px; }

  .result-banner {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding: 16px 18px; border-radius: 14px; margin: 16px 0;
    background: rgba(16,185,129,0.12); border: 1px solid rgba(52,211,153,0.35);
  }
  .pred-main { font-size: 1.45rem; font-weight: 800; }
  .badge-status {
    padding: 6px 13px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
  }
  .badge-ok { background: rgba(16,185,129,0.22); color: #6ee7b7; border: 1px solid #10b981; }
  .badge-err { background: rgba(244,63,94,0.22); color: #fda4af; border: 1px solid #f43f5e; }

  .prob-bar-row { margin-bottom: 9px; }
  .prob-bar-head { display: flex; justify-content: space-between; font-size: 0.86rem; font-weight: 600; margin-bottom: 3px; }
  .prob-track { height: 10px; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; }
  .prob-fill { height: 100%; border-radius: 999px; transition: width 0.45s cubic-bezier(.22,1,.36,1); }

  .botany-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px; margin-top: 14px;
  }
  .b-item { background: rgba(5, 18, 14, 0.65); border: 1px solid rgba(16,185,129,0.16); border-radius: 12px; padding: 12px; }
  .b-item h4 { font-size: 0.76rem; text-transform: uppercase; color: #6ee7b7; margin-bottom: 4px; }
  .b-item p { font-size: 0.87rem; color: #e2e8f0; }

  table.comp-table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.92rem; }
  table.comp-table th, table.comp-table td { padding: 12px 14px; text-align: left; border-bottom: 1px solid rgba(16,185,129,0.15); }
  table.comp-table th { color: #6ee7b7; font-size: 0.8rem; text-transform: uppercase; }
  table.comp-table tr:hover { background: rgba(16,185,129,0.07); }

  .plots-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-top: 18px; }
  @media (max-width: 600px) { .plots-grid { grid-template-columns: 1fr; } }
  .plot-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 14px; }
  .plot-card h3 { font-size: 0.98rem; color: #a7f3d0; margin-bottom: 10px; }
  .plot-card img { width: 100%; border-radius: 10px; cursor: zoom-in; background: #fff; }

  .qa-list { display: grid; gap: 14px; }
  .qa-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 18px 22px; }
  .qa-card h3 { color: #34d399; font-size: 1.05rem; margin-bottom: 8px; }
  .qa-card p { color: #e2e8f0; font-size: 0.94rem; }

  #lightbox {
    position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: none;
    place-items: center; z-index: 999; padding: 24px; cursor: zoom-out;
  }
  #lightbox img { max-width: 96vw; max-height: 92vh; border-radius: 12px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <div class="brand-icon">🌿</div>
      <div>
        <h1>FloraVision AI — Akıllı Bitki Sınıflandırma Stüdyosu</h1>
        <p>İki Aşamalı Transfer Learning (EfficientNet-B0) • Canlı Grad-CAM Görsel Açıklanabilirlik • Botanik Bilgi Sistemi</p>
      </div>
    </div>
    <div class="hw-pill" id="hwBadge">GPU Hazır</div>
  </header>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('studio', this)">🔬 Canlı Tahmin & Grad-CAM Laboratuvarı</button>
    <button class="tab-btn" onclick="switchTab('charts', this)">📊 Eğitim Sonuçları & Mimari Karşılaştırma</button>
    <button class="tab-btn" onclick="switchTab('report', this)">🎓 Ödev Soruları & Değerlendirme (7/7)</button>
  </div>

  <!-- SEKME 1: CANLI TAHMİN -->
  <section id="tab-studio" class="tab-panel active">
    <div class="studio-grid">
      <div class="panel">
        <div class="panel-title">⚙️ Model & Test Görüntüsü Seçimi</div>
        <label style="font-size:0.8rem;color:var(--muted);display:block;margin-bottom:4px;">Aktif Transfer Learning Mimarisi:</label>
        <select id="archSelect" class="arch-select" onchange="rerunCurrentIfAny()">
          <option value="efficientnet_b0">★ EfficientNet-B0 (Ana Model — Fine-Tuned)</option>
          <option value="resnet50">ResNet50 (Karşılaştırma Modeli)</option>
          <option value="mobilenet_v3_large">MobileNetV3-Large (Hafif Model)</option>
        </select>

        <label class="dropzone" id="dropzone">
          <input type="file" id="fileInput" accept="image/*" />
          <div style="font-size:2rem;margin-bottom:6px;">📸</div>
          <div style="font-weight:700;color:#a7f3d0;">Bitki Fotoğrafı Yükle veya Sürükle</div>
          <div style="font-size:0.78rem;color:var(--muted);margin-top:4px;">Papatya, Karahindiba, Gül, Ayçiçeği, Lale (JPG/PNG/WEBP)</div>
        </label>

        <div class="btn-row">
          <button class="btn btn-primary" onclick="loadRandomUnseen()">🎲 Görmediği Test Örneği Çek</button>
        </div>

        <div style="margin-top:18px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:0.85rem;font-weight:700;color:#d1fae5;">Hiç Görülmemiş Test Kümesi Örnekleri</span>
            <span style="font-size:0.73rem;color:var(--muted);">Yeşil: Doğru | Kırmızı: Hata Analizi</span>
          </div>
          <div class="sample-thumbs" id="sampleGallery"></div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-title">🧠 Yapay Zeka Karar Analizi & Grad-CAM Dikkat Haritası</div>
        <div class="vis-row">
          <div class="img-box">
            <img id="origImg" src="" alt="Giriş Görüntüsü" />
            <div class="img-cap" id="origCaption">Giriş Görüntüsü (224×224 Merkez Kırpma)</div>
          </div>
          <div class="img-box">
            <div class="blend-wrap">
              <img id="baseUnderlay" src="" alt="Alt Görüntü" />
              <img id="camImg" src="" alt="Grad-CAM" style="opacity:0.95;" />
            </div>
            <div class="img-cap">
              Grad-CAM Dikkat Odağı — Yoğunluk:
              <input type="range" min="0" max="100" value="95" oninput="document.getElementById('camImg').style.opacity=this.value/100" style="vertical-align:middle;width:95px;" />
            </div>
          </div>
        </div>

        <div class="result-banner" id="resultBanner">
          <div>
            <div style="font-size:0.78rem;color:var(--muted);text-transform:uppercase;">Tahmin Edilen Bitki Türü</div>
            <div class="pred-main" id="predTitle">Yükleniyor...</div>
            <div style="font-size:0.84rem;color:#a7f3d0;" id="predSci"></div>
          </div>
          <div style="text-align:right;">
            <div id="truthBadge"></div>
            <div style="font-size:0.8rem;color:var(--muted);margin-top:6px;" id="latencyInfo"></div>
          </div>
        </div>

        <div style="margin-top:12px;">
          <div style="font-size:0.85rem;font-weight:700;color:#a7f3d0;margin-bottom:8px;">Sınıf Olasılık Dağılımı (Softmax Güven Skorları)</div>
          <div id="probBars"></div>
        </div>

        <div style="margin-top:18px;border-top:1px solid var(--border);padding-top:14px;">
          <div style="font-size:0.95rem;font-weight:700;color:#6ee7b7;margin-bottom:4px;">📖 Botanik Taksonomi, Morfoloji & Bakım Rehberi</div>
          <p id="botanyDesc" style="font-size:0.88rem;color:#cbd5e1;margin-bottom:10px;"></p>
          <div class="botany-grid" id="botanyCards"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- SEKME 2: EĞİTİM GRAFİKLERİ -->
  <section id="tab-charts" class="tab-panel">
    <div class="panel">
      <div class="panel-title">🏆 Pretrained Transfer Learning Mimarileri Karşılaştırma Tablosu (Aynı Test Veri Seti: 556 Görsel)</div>
      <div style="overflow-x:auto;">
        <table class="comp-table" id="compTable"></table>
      </div>
    </div>

    <div class="plots-grid">
      <div class="plot-card"><h3>1. Eğitim ve Doğrulama Başarı / Kayıp Eğrileri (2 Aşamalı Transfer Learning)</h3><img src="/outputs/plots/03_egitim_egrileri_egitim_sonucu.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>2. Görmediği Test Örnekleri Üzerinde Doğru/Yanlış Tahminler ve Grad-CAM</h3><img src="/outputs/plots/07_dogru_ve_yanlis_ornek_tahminler_gradcam.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>3. Karmaşıklık Matrisi (Confusion Matrix) ve Çok Sınıflı ROC-AUC</h3><img src="/outputs/plots/05_karmasiklik_matrisi_ve_roc.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>4. EfficientNet-B0 vs MobileNetV3-Large vs ResNet50 Karşılaştırması</h3><img src="/outputs/plots/04_model_karsilastirma.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>5. t-SNE Öznitelik Uzayı Kümelenme Haritası (1280D → 2D)</h3><img src="/outputs/plots/06_tsne_ozellik_uzayi.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>6. Bitki Sınıfı Bazında Precision, Recall ve F1-Skoru</h3><img src="/outputs/plots/08_sinif_bazli_performans.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>7. 5 Bitki Türü Veri Seti Dağılımı ve Gerçek Örnekler</h3><img src="/outputs/plots/01_veri_seti_ve_ornekler.png" onclick="openLightbox(this.src)" /></div>
      <div class="plot-card"><h3>8. Eğitimde Uygulanan Veri Çoğaltma (Data Augmentation)</h3><img src="/outputs/plots/02_veri_cogaltma_augmentation.png" onclick="openLightbox(this.src)" /></div>
    </div>
  </section>

  <!-- SEKME 3: ÖDEV SORU-CEVAP -->
  <section id="tab-report" class="tab-panel">
    <div class="qa-list" id="qaList"></div>
  </section>
</div>

<div id="lightbox" onclick="this.style.display='none'"><img id="lightboxImg" src="" /></div>

<script>
let GLOBAL_METRICS = null;
let LAST_SAMPLE_ID = null;

function switchTab(name, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

function openLightbox(src) {
  document.getElementById('lightboxImg').src = src;
  document.getElementById('lightbox').style.display = 'grid';
}

function renderPrediction(data) {
  document.getElementById('origImg').src = data.orig_data_url;
  document.getElementById('baseUnderlay').src = data.orig_data_url;
  document.getElementById('camImg').src = data.gradcam_data_url;
  document.getElementById('origCaption').textContent = `Giriş: ${data.filename} (224×224)`;

  const b = data.botanical_info;
  document.getElementById('predTitle').textContent = `${b.emoji} ${data.pred_tr} (%${data.confidence.toFixed(2)})`;
  document.getElementById('predSci').textContent = `${b.scientific_name} • ${b.family}`;
  document.getElementById('latencyInfo').textContent = `Mimari: ${data.arch} • Çıkarım: ${data.inference_ms} ms (${data.device})`;

  const tb = document.getElementById('truthBadge');
  if (data.true_tr) {
    if (data.is_correct) {
      tb.innerHTML = `<span class="badge-status badge-ok">✓ DOĞRU TAHMİN (Gerçek: ${data.true_tr})</span>`;
    } else {
      tb.innerHTML = `<span class="badge-status badge-err">✕ HATALI TAHMİN (Gerçek: ${data.true_tr})</span>`;
    }
  } else {
    tb.innerHTML = `<span class="badge-status badge-ok">Harici Kullanıcı Görseli</span>`;
  }

  const barsHtml = data.probabilities.map(item => `
    <div class="prob-bar-row">
      <div class="prob-bar-head">
        <span>${item.emoji} ${item.tr_name}</span>
        <span>%${item.prob.toFixed(2)}</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${Math.max(item.prob, 0.8)}%;background:${item.color};"></div>
      </div>
    </div>
  `).join('');
  document.getElementById('probBars').innerHTML = barsHtml;

  document.getElementById('botanyDesc').textContent = b.short_desc;
  document.getElementById('botanyCards').innerHTML = `
    <div class="b-item"><h4>🔍 Grad-CAM Morfolojik İmza</h4><p>${b.morphology}</p></div>
    <div class="b-item"><h4>☀️ Güneş & Sulama İhtiyacı</h4><p><b>Işık:</b> ${b.sunlight}<br><b>Su:</b> ${b.watering}</p></div>
    <div class="b-item"><h4>🌱 Toprak & Doğal Habitat</h4><p>${b.soil} (${b.habitat})</p></div>
    <div class="b-item"><h4>⚠️ Benzer Tür Karışma Notu</h4><p>${b.confusion_notes}</p></div>
  `;
}

async function loadSampleById(sampleId) {
  LAST_SAMPLE_ID = sampleId;
  const arch = document.getElementById('archSelect').value;
  const res = await fetch(`/api/predict-sample/${sampleId}?arch=${arch}`);
  const data = await res.json();
  renderPrediction(data);
}

async function loadRandomUnseen() {
  LAST_SAMPLE_ID = null;
  const arch = document.getElementById('archSelect').value;
  const res = await fetch(`/api/random-unseen?arch=${arch}`);
  const data = await res.json();
  renderPrediction(data);
}

function rerunCurrentIfAny() {
  if (LAST_SAMPLE_ID) loadSampleById(LAST_SAMPLE_ID);
  else loadRandomUnseen();
}

async function uploadFile(file) {
  LAST_SAMPLE_ID = null;
  const arch = document.getElementById('archSelect').value;
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch(`/api/predict?arch=${arch}`, { method: 'POST', body: fd });
  const data = await res.json();
  renderPrediction(data);
}

async function initApp() {
  const res = await fetch('/api/metrics');
  GLOBAL_METRICS = await res.json();
  const pm = GLOBAL_METRICS.primary_model;
  const ds = GLOBAL_METRICS.dataset;

  document.getElementById('hwBadge').textContent = `⚡ ${GLOBAL_METRICS.hardware} • PyTorch Transfer Learning`;

  if (GLOBAL_METRICS.available_models) {
    const sel = document.getElementById('archSelect');
    Array.from(sel.options).forEach(opt => {
      if (!GLOBAL_METRICS.available_models.includes(opt.value)) {
        opt.disabled = true;
        opt.textContent += ' (Eğitim sonrası aktif)';
      }
    });
  }

  document.getElementById('kpiGrid').innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Görmediği Test Başarısı</div><div class="kpi-val">%${pm.test_acc}</div><div class="kpi-sub">${pm.test_correct} / ${pm.test_total} doğru sınıflandırma</div></div>
    <div class="kpi-card"><div class="kpi-label">Macro F1-Skoru</div><div class="kpi-val">%${pm.test_macro_f1}</div><div class="kpi-sub">En iyi Val: %${pm.best_val_acc} (Epoch ${pm.best_epoch})</div></div>
    <div class="kpi-card"><div class="kpi-label">Veri Seti Büyüklüğü</div><div class="kpi-val">${ds.totals.all.toLocaleString('tr-TR')}</div><div class="kpi-sub">5 Bitki Sınıfı (%70 / %15 / %15 Bölünmüş)</div></div>
    <div class="kpi-card"><div class="kpi-label">GPU Çıkarım Hızı</div><div class="kpi-val">${pm.inference_ms} ms</div><div class="kpi-sub">EfficientNet-B0 (${pm.model_size_mb} MB)</div></div>
  `;

  // Galeri
  const gal = document.getElementById('sampleGallery');
  gal.innerHTML = GLOBAL_METRICS.sample_predictions.map(s => `
    <div class="thumb ${s.is_correct ? 'ok' : 'err'}" onclick="loadSampleById('${s.id}')" title="Gerçek: ${s.true_tr} | Tahmin: ${s.pred_tr}">
      <img src="/${s.orig_sample_path}" />
      <div class="thumb-tag" style="color:${s.is_correct ? '#6ee7b7' : '#fda4af'}">${s.is_correct ? '✓' : '✕'} ${s.true_tr}</div>
    </div>
  `).join('');

  // Karşılaştırma Tablosu
  const rows = GLOBAL_METRICS.comparison.map(r => `
    <tr>
      <td><b>${r.display_name.replace('\n', ' ')}</b></td>
      <td style="color:#34d399;font-weight:700;">%${r.test_acc}</td>
      <td>%${r.test_macro_f1}</td>
      <td>%${r.best_val_acc}</td>
      <td>${r.total_params_m} M</td>
      <td>${r.model_size_mb} MB</td>
      <td>${r.inference_ms} ms</td>
      <td>${r.train_time_sec} sn</td>
    </tr>
  `).join('');
  document.getElementById('compTable').innerHTML = `
    <thead><tr><th>Pretrained Model</th><th>Test Accuracy</th><th>Macro F1</th><th>En İyi Val Acc</th><th>Parametre</th><th>Boyut</th><th>Çıkarım Hızı</th><th>Eğitim Süresi</th></tr></thead>
    <tbody>${rows}</tbody>
  `;

  // 7 Soru Cevap
  const wrongExamples = GLOBAL_METRICS.sample_predictions.filter(s => !s.is_correct);
  const wrongSummary = wrongExamples.map(w => `${w.true_tr} bitkisinin %${w.confidence} olasılıkla ${w.pred_tr} olarak tahmin edilmesi (${w.source_filename})`).join('; ');

  const qas = [
    ["1. Hangi problemi seçtiniz?", "Doğal ortam koşullarında çekilmiş bitki fotoğraflarından 5 farklı bitki türünün (Papatya, Karahindiba, Gül, Ayçiçeği ve Lale) otomatik olarak tanınması ve Grad-CAM dikkat haritalarıyla görsel olarak açıklanması problemini seçtik."],
    ["2. Hangi veri setini kullandınız?", `Google / TensorFlow tarafından derlenen 5 sınıflı gerçek fotoğraf veri setini (flower_photos.tgz — toplam ${ds.totals.all} görüntü) kullandık. Veri seti katmanlı (stratified) biçimde %70 Eğitim (${ds.totals.train}), %15 Doğrulama (${ds.totals.val}) ve eğitimde hiç görülmemiş %15 Test (${ds.totals.test}) olarak ayrılmıştır.`],
    ["3. Hangi hazır modeli kullandınız?", "Ana model olarak ImageNet-1K üzerinde önceden eğitilmiş EfficientNet-B0 mimarisini kullandık. Ayrıca bilimsel karşılaştırma amacıyla aynı veri bölünmesi üzerinde MobileNetV3-Large ve ResNet50 modellerini de Transfer Learning ile eğittik."],
    ["4. Neden bu modeli tercih ettiniz?", `EfficientNet-B0; derinlik, genişlik ve çözünürlüğü dengeli büyüten Compound Scaling (Bileşik Ölçekleme) yaklaşımı ve MBConv + Squeeze-and-Excitation dikkat blokları sayesinde bitki taç yaprak dokularını çok az parametreyle (${pm.total_params_m}M parametre, ${pm.model_size_mb} MB boyut) yüksek doğrulukla yakalamaktadır.`],
    ["5. Modelinizin elde ettiği başarı sonucu nedir?", `İki aşamalı Transfer Learning (5 epoch Frozen Backbone + 10 epoch Fine-Tuning) sonucunda EfficientNet-B0 modelimiz doğrulama kümesinde %${pm.best_val_acc}, eğitim sırasında hiç görmediği 556 görüntülük Test kümesinde ise %${pm.test_acc} Doğruluk (Accuracy) ve %${pm.test_macro_f1} Macro F1-Skoru elde etmiştir.`],
    ["6. Model hangi örneklerde hata yaptı?", `Model toplam ${pm.test_total} test görüntüsünün yalnızca ${pm.test_wrong} tanesinde hata yapmıştır. Hatalar çoğunlukla henüz açmamış gonca evresindeki Gül ile Lale arasında, sıra dışı ışık/arka plan karmaşası içeren karelerde veya yakın plan sarı çiçek dokularında (örn: ${wrongSummary}) gerçekleşmiştir. Grad-CAM analizleri, hatalı örneklerde arka plandaki ikincil bitki dokularının veya alışılmadık çekim açısının etkili olduğunu kanıtlamaktadır.`],
    ["7. Sizce uygulama nasıl geliştirilebilir?", "Daha yüksek çözünürlüklü giriş (300×300 / EfficientNet-B3), yaprak-gövde-çiçek çoklu organ veri seti genişletmesi (örn. 50+ yerel Anadolu bitki türü), Test-Time Augmentation (TTA), odak kaybı (Focal Loss) ve mobil cihazlarda çevrimdışı saha kullanımı için ONNX / TensorRT / TFLite kuantizasyonu ile geliştirilebilir."]
  ];
  document.getElementById('qaList').innerHTML = qas.map(([q, a]) => `<div class="qa-card"><h3>${q}</h3><p>${a}</p></div>`).join('');

  if (GLOBAL_METRICS.sample_predictions.length > 0) {
    loadSampleById(GLOBAL_METRICS.sample_predictions[0].id);
  }
}

const dz = document.getElementById('dropzone');
const fi = document.getElementById('fileInput');
fi.addEventListener('change', e => { if (e.target.files[0]) uploadFile(e.target.files[0]); });
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag');
  if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});

initApp();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(HTML_PAGE)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)

