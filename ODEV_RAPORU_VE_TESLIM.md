# 🌿 Uygulama Ödevi – Transfer Learning ile Görüntü Sınıflandırma
## FloraVision AI: İki Aşamalı Transfer Learning ve Grad-CAM ile Bitki Türü Sınıflandırma Sistemi

---

## 1. Veri Seti Bağlantısı ve Açıklaması
- **Veri Seti Adı:** Google / TensorFlow Botanical Flower Photos Dataset (5 Bitki Sınıfı)
- **Resmi İndirme Bağlantısı:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
- **Toplam Görüntü Sayısı:** **3,670** adet gerçek dış ortam RGB bitki fotoğrafı
- **Veri Bölünmesi (Stratified Split, Seed=42):**
  - **Eğitim Kümesi (%70):** 2,567 görüntü
  - **Doğrulama Kümesi (%15):** 547 görüntü
  - **Hiç Görülmemiş Test Kümesi (%15):** 556 görüntü *(Eğitim ve hiperparametre seçiminde kesinlikle kullanılmamıştır)*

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
| **EfficientNet-B0 (Ana Model)** | **%93.71** | %93.39 | %93.78 | 4.34 M | 16.83 MB | 4.89 ms |
| **MobileNetV3-Large** | **%93.53** | %93.42 | %94.15 | 3.22 M | 12.48 MB | 4.18 ms |
| **ResNet50** | **%96.22** | %96.09 | %95.25 | 24.03 M | 91.99 MB | 4.05 ms |

![Mimari Karşılaştırma](outputs/plots/04_model_karsilastirma.png)

### Bitki Türü Bazında Test Performansı (556 Görmediği Görüntü)
| Bitki Sınıfı | Toplam Veri | Test Verisi | Precision | Recall | F1-Skoru | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🌼 Papatya** (*Bellis perennis / Leucanthemum vulgare*) | 633 | 96 | %91.26 | %97.92 | **%94.47** | 0.9982 |
| **🌾 Karahindiba** (*Taraxacum officinale*) | 898 | 136 | %97.74 | %95.59 | **%96.65** | 0.9980 |
| **🌹 Gül** (*Rosa spp.*) | 641 | 97 | %94.05 | %81.44 | **%87.29** | 0.9882 |
| **🌻 Ayçiçeği** (*Helianthus annuus*) | 699 | 106 | %92.92 | %99.06 | **%95.89** | 0.9995 |
| **🌷 Lale** (*Tulipa spp.*) | 799 | 121 | %91.87 | %93.39 | **%92.62** | 0.9849 |

![Karmaşıklık Matrisi ve ROC](outputs/plots/05_karmasiklik_matrisi_ve_roc.png)
![t-SNE Öznitelik Uzayı](outputs/plots/06_tsne_ozellik_uzayi.png)

---

## 3. Modelin Daha Önce Görmediği Örnekler Üzerinde Tahminleri (Doğru & Yanlış Örnekler + Grad-CAM)

Aşağıda eğitimde hiç yer almamış Test kümesinden **8 farklı örnek tahmin** (5 farklı sınıftan doğru tahmin ve 3 hatalı tahmin) ve modelin görüntünün neresine odaklandığını gösteren **Grad-CAM dikkat haritaları** yer almaktadır:

| # | Dosya Adı | Gerçek Sınıf | Model Tahmini | Güven Oranı | Durum | Grad-CAM & Morfolojik Yorum |
| :-: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `9054268881_19792c5203_n.jpg` | **Papatya** | **Papatya** | %99.36 | ✅ Doğru | Merkez taç yaprak ve doku imzası net yakalandı. |
| 2 | `14021281124_89cc388eac_n.jpg` | **Karahindiba** | **Karahindiba** | %99.36 | ✅ Doğru | Merkez taç yaprak ve doku imzası net yakalandı. |
| 3 | `2675221506_5286c0595f.jpg` | **Gül** | **Gül** | %99.1 | ✅ Doğru | Merkez taç yaprak ve doku imzası net yakalandı. |
| 4 | `2949654221_909b0c86a1_n.jpg` | **Ayçiçeği** | **Ayçiçeği** | %99.72 | ✅ Doğru | Merkez taç yaprak ve doku imzası net yakalandı. |
| 5 | `7166644048_b00a14f01b.jpg` | **Lale** | **Lale** | %99.38 | ✅ Doğru | Merkez taç yaprak ve doku imzası net yakalandı. |
| 6 | `2813658587_337eeef124_n.jpg` | **Lale** | **Gül** | %98.44 | ❌ Yanlış | Katmerli (çok yapraklı) kırmızı/pembe kültür laleleri üstten çekildiğinde Gül ile yüksek morfolojik benzerlik gösterir. |
| 7 | `17040847367_b54d05bf52.jpg` | **Gül** | **Lale** | %92.34 | ❌ Yanlış | Henüz tam açmamış kırmızı/pembe Lale goncaları ile kapalı Gül goncaları benzer renk ve silüet nedeniyle karışabilir. |
| 8 | `5212885371_fe27c406a2_n.jpg` | **Gül** | **Ayçiçeği** | %89.16 | ❌ Yanlış | Henüz tam açmamış kırmızı/pembe Lale goncaları ile kapalı Gül goncaları benzer renk ve silüet nedeniyle karışabilir. |

![Örnek Tahminler ve Grad-CAM](outputs/plots/07_dogru_ve_yanlis_ornek_tahminler_gradcam.png)

---

## 4. Kısa Açıklama – Ödev Sorularının Cevapları

### 1. Hangi problemi seçtiniz?
Doğal yaşam alanlarında çekilmiş fotoğraflardan **5 farklı bitki türünün** (*Papatya, Karahindiba, Gül, Ayçiçeği, Lale*) derin öğrenme ile otomatik sınıflandırılması ve modelin karar verirken bitkinin hangi morfolojik bölgelerine odaklandığının **Grad-CAM** ile görselleştirilmesi problemini seçtik.

### 2. Hangi veri setini kullandınız?
Google / TensorFlow tarafından yayınlanan **5 sınıflı gerçek bitki fotoğrafları veri setini** (`flower_photos.tgz`, toplam **3,670** görüntü) kullandık. Veri seti Papatya (633), Karahindiba (898), Gül (641), Ayçiçeği (699) ve Lale (799) sınıflarından oluşmakta olup %70 eğitim, %15 doğrulama ve %15 hiç görülmemiş test verisi olarak ayrılmıştır.

### 3. Hangi hazır modeli kullandınız?
Ana model olarak ImageNet-1K ağırlıklarıyla önceden eğitilmiş **EfficientNet-B0** modelini kullandık. Ek olarak seçimimizi bilimsel olarak doğrulamak için **MobileNetV3-Large** ve **ResNet50** modellerini de aynı koşullarda eğittik.

### 4. Neden bu modeli tercih ettiniz?
EfficientNet-B0, ağ derinliği, kanal genişliği ve giriş çözünürlüğünü eşzamanlı optimize eden **Compound Scaling** mimarisine ve kanal bazlı dikkat sağlayan **Squeeze-and-Excitation (SE)** bloklarına sahiptir. Karşılaştırmalı deneylerimizde ResNet50 **%96.22** doğruluk için **91.99 MB** ağırlık boyutu gerektirirken, **EfficientNet-B0** yaklaşık **5.5 kat daha küçük boyutla (16.83 MB, 4.34M parametre)** **%93.71** test başarısına ulaşarak doğruluk, hız ve bellek verimliliği arasında en optimum mühendislik dengesini sağlamıştır. (Canlı web uygulamamızda her üç eğitilmiş model arasında anlık geçiş yapılabilmektedir.)

### 5. Modelinizin elde ettiği başarı sonucu nedir?
Modelimiz doğrulama kümesinde **%93.78**, daha önce hiç görmediği 556 görüntülük test kümesinde ise **%93.71 Doğruluk (Accuracy)** ve **%93.39 Macro F1-Skoru** elde etmiştir (556 test örneğinin 521 tanesi doğru sınıflandırılmıştır).

### 6. Model hangi örneklerde hata yaptı?
Model toplam 556 test görüntüsünün yalnızca **35** tanesinde hata yapmıştır. Hatalar özellikle:
- Henüz tam açmamış kırmızı/pembe **Gül** ile **Lale** goncalarının kapalı kadeh formunda birbirine çok benzemesi,
- Yakın plan çekilmiş yoğun sarı **Karahindiba** ile **Ayçiçeği** örneklerinde merkez polen tablasının kadraj dışında kalması,
- Kadrajda birden fazla bitki türünün veya baskın arka plan objelerinin bulunması durumlarında meydana gelmiştir.

### 7. Sizce uygulama nasıl geliştirilebilir?
- Giriş çözünürlüğü `300×300` piksele çıkarılarak (`EfficientNet-B2/B3`) ince yaprak damar detayları daha hassas yakalanabilir.
- Çiçeklerin yanı sıra yaprak, gövde ve meyve görüntülerini kapsayan daha geniş bir taksonomik veri seti (50+ bitki türü ve bitki hastalıkları) eklenebilir.
- Sınır örnekler için **Test-Time Augmentation (TTA)** ve zor sınıflara odaklanan **Focal Loss** uygulanabilir.
- Model **ONNX / TensorRT / TFLite** formatına dönüştürülerek mobil cihazlarda internet gerektirmeyen gerçek zamanlı kamera uygulaması haline getirilebilir.
