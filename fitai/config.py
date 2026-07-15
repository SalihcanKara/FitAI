"""
config.py
─────────
Tüm uygulama yapılandırması tek noktadan yönetilir.
Egzersiz parametrelerini buradan ayarlamak için kod değiştirmek yeterlidir.
"""
from dataclasses import dataclass, field
from typing import Dict, Literal


# =============================================================================
# RENKLER  (OpenCV — BGR formatı) · PREMIUM "tech HUD" paleti
#   Not: OpenCV BGR kullanır. Yorumlardaki #hex değerleri RGB karşılığıdır.
# =============================================================================
BG_DARK       = (22, 15, 11)     # #0b0f16  derin navy zemin
BG_PANEL      = (29, 20, 16)     # #10141d  sidebar
BG_CARD       = (47, 34, 24)     # #18222f  kart
BORDER_LIGHT  = (82, 58, 42)     # #2a3a52
BORDER_SUBTLE = (56, 40, 28)     # #1c2838

TEXT_PRIMARY   = (247, 244, 238) # #eef4f7
TEXT_SECONDARY = (198, 182, 166) # #a6b6c6
TEXT_MUTED     = (144, 124, 107) # #6b7c90

STATE_GOOD   = (122, 224, 75)    # #4be07a  yeşil (doğru)
STATE_WARN   = (61, 155, 255)    # #ff9b3d  amber (uyarı)
STATE_BAD    = (97, 81, 255)     # #ff5161  kırmızı (yanlış)
STATE_INFO   = (232, 227, 39)    # #27e3e8  cyan (vurgu)
STATE_ACCENT = (60, 255, 182)    # #b6ff3c  lime (ikincil vurgu)

SKEL_JOINT = (243, 240, 90)      # #5af0f3  cyan2 (eklem noktaları)
SKEL_BONE  = (200, 180, 127)     # #7fb4c8  kemik çizgileri

# Premium kısayollar (ui.py daha okunaklı kullansın diye)
CYAN   = STATE_INFO
CYAN2  = SKEL_JOINT
LIME   = STATE_ACCENT
RED    = STATE_BAD
AMBER  = STATE_WARN
OK     = STATE_GOOD

DurumKodu = Literal["dogru", "uyari", "yanlis"]


def durum_rengi(durum: str):
    return {"dogru": STATE_GOOD, "uyari": STATE_WARN,
            "yanlis": STATE_BAD}.get(durum, TEXT_MUTED)


def durum_etiketi(durum: str) -> str:
    return {"dogru": "Doğru", "uyari": "Uyarı",
            "yanlis": "Yanlış"}.get(durum, "—")


def durum_onay_etiketi(durum: str) -> str:
    """Sidebar 'Form Onayı' satırı (poster ile aynı dil)."""
    return {"dogru": "ONAYLANDI", "uyari": "DİKKAT",
            "yanlis": "RİSKLİ"}.get(durum, "—")


# =============================================================================
# EGZERSİZ KONFİGÜRASYONU
# =============================================================================
@dataclass
class ExerciseConfig:
    """Tek bir egzersiz için tüm algoritmik parametreler."""
    code: str
    name: str
    aciklama: str

    stance: Literal["yan", "on"]

    # Faz algoritması eşikleri
    yukari_esik: float
    asagi_esik: float
    baslangic_faz: Literal["yukari", "asagi"]

    # ROM referansları
    ideal_min_aci: float
    ideal_max_aci: float
    min_rom_derece: float

    # Konsantrik (kaldırma) yönü
    konsantrik_yon: Literal["artiyor", "azaliyor"] = "azaliyor"

    # Varsayılan antrenman hedefleri
    default_sets: int = 3
    default_reps: int = 10
    rest_seconds: int = 60

    # Tempo referansları
    ideal_konsantrik_sure: float = 1.5
    ideal_eksantrik_sure:  float = 2.5

    min_sets: int = 1
    max_sets: int = 6
    min_reps: int = 3
    max_reps: int = 25
    min_rest: int = 15
    max_rest: int = 180

    # ---- Duruş / stabilite ("cheat" tekrar) kontrolü ----
    # Gövde vektörünün (kalça-orta → omuz-orta) dikeyle yapabileceği max açı (°).
    # Aşılırsa "gövde eğiliyor / kamburlaşma" riski işaretlenir.
    govde_max_egim: float = 18.0
    # Omuz-orta noktasının rep başındaki konumuna göre yatay salınımı
    # (gövde boyuna oran). Aşılırsa "belden çalma / momentum" işaretlenir.
    govde_salinim_esik: float = 0.22
    # Kulak-omuz-kalça açısı bu değerin altına inerse sırt yuvarlanmış
    # sayılır (deadlift kamburlaşma tespiti, °).
    sirt_yuvarlanma_esik: float = 150.0
    # Zaman filtresi: ihlal en az bu kadar ardışık kare sürerse uyarı tetiklenir
    durus_min_kare: int = 6
    # Uyarının sönmesi için gereken ardışık temiz kare (titreşimi önler)
    durus_birakma_kare: int = 8

    # ---- Canlı faz rehberi ----
    # ROM ilerlemesi dilim sınırları (0=başlangıç/dip konumu, 1=zirve).
    # Zirve sınırı, faz eşiğinin ROM'daki konumundan biraz ÖNCE olmalı ki
    # "zirve" metni faz dönmeden görünebilsin.
    rehber_dip_oran: float = 0.30    # ilerleme <= bu → "dip" dilimi
    rehber_zirve_oran: float = 0.78  # ilerleme >= bu → "zirve" dilimi
    # Anahtar: yön (kon=konsantrik, eks=eksantrik) × ROM konumu (dip/orta/zirve)
    faz_rehber_metinleri: Dict[str, str] = field(default_factory=lambda: {
        "kon_dip":   "Yavaşça kaldır",
        "kon_orta":  "Kaldırmaya devam et",
        "kon_zirve": "Zirve",
        "eks_zirve": "Şimdi yavaşça indir",
        "eks_orta":  "İndirmeye devam et",
        "eks_dip":   "Başlangıç",
    })


EXERCISES: Dict[str, ExerciseConfig] = {
    "curl": ExerciseConfig(
        code="curl",
        name="Dumbbell Curl",
        aciklama="Kameraya yan durun - Dirsek sabit kalsin",
        stance="yan",
        yukari_esik=150, asagi_esik=60, baslangic_faz="yukari",
        ideal_min_aci=40, ideal_max_aci=170, min_rom_derece=70,
        konsantrik_yon="azaliyor",
        default_sets=3, default_reps=10, rest_seconds=60,
        govde_max_egim=15.0, govde_salinim_esik=0.22,
        faz_rehber_metinleri={
            "kon_dip":   "Yavaşça kaldır",
            "kon_orta":  "Kaldırmaya devam et",
            "kon_zirve": "Tam kapanış",
            "eks_zirve": "Şimdi yavaşça indir",
            "eks_orta":  "İndirmeye devam et",
            "eks_dip":   "Tam açılım",
        },
    ),
    "deadlift": ExerciseConfig(
        code="deadlift",
        name="Deadlift",
        aciklama="Kameraya yan durun - Sirti duz, kalca menteşesi",
        stance="yan",
        yukari_esik=160, asagi_esik=115, baslangic_faz="yukari",
        ideal_min_aci=100, ideal_max_aci=175, min_rom_derece=50,
        konsantrik_yon="artiyor",
        default_sets=3, default_reps=8, rest_seconds=90,
        ideal_konsantrik_sure=1.5, ideal_eksantrik_sure=2.0,
        # Deadlift'te gövde eğimi hareketin doğası (kalça menteşesi) —
        # eğim kontrolü fiilen devre dışı; sırt yuvarlanması denetlenir.
        govde_max_egim=80.0, sirt_yuvarlanma_esik=150.0,
        # yukari_esik=160 ROM'da 0.80'e denk geliyor; "Dik dur" görünebilsin
        # diye zirve dilimi daha erken başlar.
        rehber_zirve_oran=0.70,
        faz_rehber_metinleri={
            "kon_dip":   "Topuktan it, kalk",
            "kon_orta":  "Kalkmaya devam et",
            "kon_zirve": "Dik dur",
            "eks_zirve": "Şimdi yavaşça eğil",
            "eks_orta":  "İnmeye devam et",
            "eks_dip":   "Başlangıç",
        },
    ),
    "lateral": ExerciseConfig(
        code="lateral",
        name="Lateral Raise",
        aciklama="Kameraya on durun - Kollari omuz hizasina kaldirin",
        stance="on",
        yukari_esik=75, asagi_esik=30, baslangic_faz="asagi",
        ideal_min_aci=15, ideal_max_aci=90, min_rom_derece=50,
        konsantrik_yon="artiyor",
        default_sets=3, default_reps=12, rest_seconds=60,
        govde_max_egim=12.0, govde_salinim_esik=0.25,
        faz_rehber_metinleri={
            "kon_dip":   "Yavaşça kaldır",
            "kon_orta":  "Kaldırmaya devam et",
            "kon_zirve": "Omuz hizası",
            "eks_zirve": "Şimdi yavaşça indir",
            "eks_orta":  "İndirmeye devam et",
            "eks_dip":   "Başlangıç",
        },
    ),
}


# =============================================================================
# UYGULAMA AYARLARI
# =============================================================================
@dataclass
class AppSettings:
    """Runtime'da değiştirilebilen global ayarlar."""
    ema_alpha: float = 0.18
    min_faz_karesi: int = 6

    yon_pencere: int = 6
    yon_esigi: float = 1.2

    mesaj_min_bekleme: int = 7

    min_tespit_guveni: float = 0.6
    min_takip_guveni: float = 0.6

    session_dir: str = "sessions"

    sidebar_w: int = 360
    show_skeleton: bool = True
    show_angle_badges: bool = True

    # ---- Canlı faz rehberi (alt-orta rehber şeridi) ----
    # Dilim sınırları egzersiz bazlıdır → ExerciseConfig.rehber_dip_oran /
    # rehber_zirve_oran. Buradakiler global davranış ayarları.
    show_rehber: bool = True
    # Rehber metninin değişmesi için gereken ardışık kare (titreme önleme)
    rehber_min_kare: int = 4
    # Opsiyonel "Daha yavaş" ipucu: açı hızı (°/sn) bu eşiği aşarsa
    rehber_tempo_ipucu: bool = True
    rehber_hiz_esik: float = 160.0

    kamera_indeks: int = 0
    kamera_w: int = 960
    kamera_h: int = 720


# MediaPipe model
MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
    "/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
