"""
pose_utils.py
─────────────
MediaPipe pose landmark'ları ile çalışan saf geometri fonksiyonları.
Hiçbir state içermez, hepsi pure function.
"""
import numpy as np
from mediapipe.tasks.python import vision as mp_vision


L = mp_vision.PoseLandmark  # Kısayol


# =============================================================================
# AÇI HESABI
# =============================================================================
def calculate_angle(a, b, c) -> float:
    """
    3 nokta arasındaki açıyı derece cinsinden döndürür (b köşe noktası).
    Noktalar [x, y] veya [x, y, z] olabilir.
    """
    a, b, c = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64)
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_t)))


def get_xy(lm, idx) -> list:
    """2D (ekran koordinatı) landmark pozisyonu."""
    p = lm[idx]
    return [p.x, p.y]


def get_xyz(lm, idx) -> list:
    """3D (z = derinlik) landmark pozisyonu."""
    p = lm[idx]
    return [p.x, p.y, p.z]


def get_visibility(lm, idx) -> float:
    """Landmark görünürlüğü (0-1). 0.5 altı güvenilmez."""
    return getattr(lm[idx], "visibility", 1.0)


# =============================================================================
# DURUŞ TESPİTİ (stance detection)
# =============================================================================
def check_yan_durus(lm, esik: float = 0.10) -> bool:
    """Kullanıcı kameraya yan mı? (omuzlar arası Z farkı)"""
    return abs(lm[L.LEFT_SHOULDER.value].z - lm[L.RIGHT_SHOULDER.value].z) >= esik


def check_on_durus(lm, esik: float = 0.15) -> bool:
    """Kullanıcı kameraya ön mü?"""
    return abs(lm[L.LEFT_SHOULDER.value].z - lm[L.RIGHT_SHOULDER.value].z) < esik


def check_stance(lm, stance: str) -> bool:
    """Egzersizin gerektirdiği duruş doğru mu?"""
    return check_yan_durus(lm) if stance == "yan" else check_on_durus(lm)


def get_active_side(lm) -> str:
    """Hangi taraf kameraya daha yakın?"""
    return "sol" if lm[L.LEFT_SHOULDER.value].z < lm[L.RIGHT_SHOULDER.value].z else "sag"


def side_idx(taraf: str) -> dict:
    """Sol/sağ için landmark indeksleri sözlüğü."""
    if taraf == "sol":
        return {
            "omuz":   L.LEFT_SHOULDER.value, "dirsek": L.LEFT_ELBOW.value,
            "bilek":  L.LEFT_WRIST.value,    "kalca":  L.LEFT_HIP.value,
            "diz":    L.LEFT_KNEE.value,     "ayak":   L.LEFT_ANKLE.value,
        }
    return {
        "omuz":   L.RIGHT_SHOULDER.value, "dirsek": L.RIGHT_ELBOW.value,
        "bilek":  L.RIGHT_WRIST.value,    "kalca":  L.RIGHT_HIP.value,
        "diz":    L.RIGHT_KNEE.value,     "ayak":   L.RIGHT_ANKLE.value,
    }


# =============================================================================
# İSKELET ÇİZİM BAĞLANTILARI
# =============================================================================
# Önemli iskelet bağlantıları (görselleştirme için)
SKELETON_EDGES = [
    # Yüz
    (L.LEFT_SHOULDER.value,  L.RIGHT_SHOULDER.value),
    # Sol kol
    (L.LEFT_SHOULDER.value,  L.LEFT_ELBOW.value),
    (L.LEFT_ELBOW.value,     L.LEFT_WRIST.value),
    # Sağ kol
    (L.RIGHT_SHOULDER.value, L.RIGHT_ELBOW.value),
    (L.RIGHT_ELBOW.value,    L.RIGHT_WRIST.value),
    # Gövde
    (L.LEFT_SHOULDER.value,  L.LEFT_HIP.value),
    (L.RIGHT_SHOULDER.value, L.RIGHT_HIP.value),
    (L.LEFT_HIP.value,       L.RIGHT_HIP.value),
    # Sol bacak
    (L.LEFT_HIP.value,       L.LEFT_KNEE.value),
    (L.LEFT_KNEE.value,      L.LEFT_ANKLE.value),
    # Sağ bacak
    (L.RIGHT_HIP.value,      L.RIGHT_KNEE.value),
    (L.RIGHT_KNEE.value,     L.RIGHT_ANKLE.value),
]

# Öne çıkarılacak eklemler
KEY_JOINTS = [
    L.LEFT_SHOULDER.value,  L.RIGHT_SHOULDER.value,
    L.LEFT_ELBOW.value,     L.RIGHT_ELBOW.value,
    L.LEFT_WRIST.value,     L.RIGHT_WRIST.value,
    L.LEFT_HIP.value,       L.RIGHT_HIP.value,
    L.LEFT_KNEE.value,      L.RIGHT_KNEE.value,
    L.LEFT_ANKLE.value,     L.RIGHT_ANKLE.value,
]
