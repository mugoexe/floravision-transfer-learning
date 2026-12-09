"""
FloraVision AI - Botanik Bilgi Tabanı ve Sınıf Meta Verileri
5 Farklı Bitki Türü için Taksonomik, Morfolojik ve Ekolojik Veriler
"""

CLASS_KEYS = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

CLASS_NAMES_TR = {
    "daisy": "Papatya",
    "dandelion": "Karahindiba",
    "roses": "Gül",
    "sunflowers": "Ayçiçeği",
    "tulips": "Lale",
}

BOTANICAL_DB = {
    "daisy": {
        "key": "daisy",
        "tr_name": "Papatya",
        "scientific_name": "Bellis perennis / Leucanthemum vulgare",
        "family": "Asteraceae (Papatyagiller)",
        "badge_color": "#facc15",
        "emoji": "🌼",
        "short_desc": "Merkezde sarı tüpsü çiçekçikler ve çevresinde ışınsal dizilmiş beyaz dilsi taç yapraklardan oluşan kompozit bitki.",
        "morphology": (
            "Sarı-turuncu kubbeli disk merkezi ve simetrik radyal beyaz taç yaprak halkası en güçlü görsel imzasıdır. "
            "Model özellikle sarı polen diski ile beyaz yapraklar arasındaki keskin kontrast sınırına odaklanır."
        ),
        "habitat": "Ilıman çayırlar, yol kenarları, güneşli açık alanlar",
        "sunlight": "Tam Güneş / Yarı Gölge (Günde 6+ saat)",
        "watering": "Orta düzey — Toprak yüzeyi kurudukça sulama",
        "soil": "İyi drene edilmiş, hafif nemli ve organik maddece zengin toprak",
        "ecological_role": "Erken ilkbahardan sonbahara kadar arılar ve tozlayıcı böcekler için kritik nektar kaynağıdır.",
        "confusion_notes": "Sarı merkezi geniş olduğunda genç Ayçiçeği ile veya beyaz/açık renkli Karahindiba formlarıyla karışabilir.",
    },
    "dandelion": {
        "key": "dandelion",
        "tr_name": "Karahindiba",
        "scientific_name": "Taraxacum officinale",
        "family": "Asteraceae (Papatyagiller)",
        "badge_color": "#eab308",
        "emoji": "🌾",
        "short_desc": "İki farklı morfolojik evresiyle bilinen çok yıllık otsu bitki: yoğun sarı çiçek başı ve küresel beyaz uçucu tohum küresi (pappus).",
        "morphology": (
            "Çiçeklenme evresinde merkezden dışa katmanlı ince sarı dilsi yaprakçıklar; olgunlaşma evresinde ise "
            "paraşüt benzeri tüylü beyaz tohum küresi (üfleme topu) görülür. İnce lifli radyal doku ayırt edicidir."
        ),
        "habitat": "Çayırlar, meralar, parklar ve dağ yamaçları",
        "sunlight": "Tam Güneş / Yarı Gölge",
        "watering": "Düşük-Orta — Kuraklığa yüksek dayanıklılık (derin kazık kök)",
        "soil": "Hemen her toprak tipine uyumlu, azotça zengin toprakları sever",
        "ecological_role": "İlkbaharda arıların ilk besin kaynaklarındandır; derin kökleri sıkışmış toprağı havalandırır.",
        "confusion_notes": "Sarı çiçek evresinde yakın çekim Ayçiçeği ile; tohum küresi evresinde ise beyaz Papatya ile görsel benzerlik taşıyabilir.",
    },
    "roses": {
        "key": "roses",
        "tr_name": "Gül",
        "scientific_name": "Rosa spp.",
        "family": "Rosaceae (Gülgiller)",
        "badge_color": "#f43f5e",
        "emoji": "🌹",
        "short_desc": "Spiral düzende üst üste binen kadifemsi taç yaprakları, dikenli gövdesi ve tırtıklı yapraklarıyla tanınan odunsu çalı bitkisi.",
        "morphology": (
            "Merkezden dışa doğru sarmal (spiral) kıvrımlarla açılan katmanlı taç yapraklar ve kenarları testere dişli "
            "koyu yeşil bileşik yapraklar en belirgin görsel özniteliklerdir."
        ),
        "habitat": "Bahçeler, ılıman kuşağın güneşli yamaçları ve kültür peyzajları",
        "sunlight": "Tam Güneş (Günde en az 6 saat doğrudan ışık)",
        "watering": "Düzenli derin sulama — Yaprakları ıslatmadan kök bölgesine",
        "soil": "Hafif asidik (pH 6.0-6.5), killi-tınlı ve besince zengin toprak",
        "ecological_role": "Kuşburnu meyveleri kışın kuşlar için C vitamini deposudur; uçucu yağları parfümeri ve fitoterapide kullanılır.",
        "confusion_notes": "Henüz tam açmamış kırmızı/pembe Lale goncaları ile kapalı Gül goncaları benzer renk ve silüet nedeniyle karışabilir.",
    },
    "sunflowers": {
        "key": "sunflowers",
        "tr_name": "Ayçiçeği",
        "scientific_name": "Helianthus annuus",
        "family": "Asteraceae (Papatyagiller)",
        "badge_color": "#f97316",
        "emoji": "🌻",
        "short_desc": "Fibonacci sarmalı dizilimli geniş koyu kahverengi tohum tablası ve parlak sarı taç yapraklarıyla fototropik (güneşe yönelen) tarım ve süs bitkisi.",
        "morphology": (
            "Geniş çaplı koyu kahverengi/siyah merkez tablası (disk çiçekçikleri) ve çevresindeki kalın parlak sarı "
            "taç yaprak halkası yüksek ayırt edicilik sağlar."
        ),
        "habitat": "Açık tarım arazileri, ovalar ve tam güneşli bahçeler",
        "sunlight": "Tam Güneş (Günde 7-8+ saat doğrudan güneş)",
        "watering": "Orta-Yüksek — Büyüme ve tabla oluşumu döneminde düzenli su",
        "soil": "Derin, iyi drene olan, organik maddece zengin alüvyal topraklar",
        "ecological_role": "Bitkisel yağ üretiminin ana kaynağıdır; geniş çiçek tablası polinatör böcekler ve tohumcul kuşlar için mikro-ekosistem oluşturur.",
        "confusion_notes": "Merkez tablası açık sarı olan genç bireyler yakın planda sarı Karahindiba veya sarı Papatya türleriyle karışabilir.",
    },
    "tulips": {
        "key": "tulips",
        "tr_name": "Lale",
        "scientific_name": "Tulipa spp.",
        "family": "Liliaceae (Zambakgiller)",
        "badge_color": "#a855f7",
        "emoji": "🌷",
        "short_desc": "Soğanlı, tek dik sap üzerinde kadeh/çan formunda 6 tepal yapraktan oluşan, Anadolu ve Orta Asya kökenli ikonik ilkbahar bitkisi.",
        "morphology": (
            "Yukarı doğru uzanan pürüzsüz oval kadeh/kupa geometrisi, mumsu geniş mızraksı taban yaprakları ve "
            "keskin tepal kenarları konvolüsyonel filtreler tarafından kolayca yakalanır."
        ),
        "habitat": "Kışı soğuk, ilkbaharı serin-nemli dağ bozkırları ve kültür bahçeleri",
        "sunlight": "Tam Güneş / Hafif Yarı Gölge",
        "watering": "İlkbahar gelişiminde orta nem; yaz dinlenme döneminde kuru toprak",
        "soil": "Kum-tın karışımı, su tutmayan çok iyi drene edilmiş toprak",
        "ecological_role": "Anadolu biyoçeşitliliğinin sembol türlerindendir; erken bahar tozlayıcılarını destekler.",
        "confusion_notes": "Katmerli (çok yapraklı) kırmızı/pembe kültür laleleri üstten çekildiğinde Gül ile yüksek morfolojik benzerlik gösterir.",
    },
}

