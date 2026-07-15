"""
analyzer.py
───────────
Egzersiz bazlı form analizi ve gerçek-zamanlı geri bildirim mesajları.
Her analyzer: (aci, landmarks) → (durum_kodu, mesaj) döndürür.

Önemli: Mesajlar kısa (≤30 karakter), eyleme dönük (ne yapmalı) ve
hareketin gerçek evresine göre üretilir.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .config import ExerciseConfig
from .pose_utils import calculate_angle, get_xy, side_idx, L
from .state import ZamanFiltresi


@dataclass
class FormAnalizi:
    """Anlık form geri bildirimi."""
    durum: str            # dogru | uyari | yanlis
    mesaj: str            # kullanıcıya gösterilecek kısa mesaj
    ipucu: str = ""       # opsiyonel daha detaylı ipucu


# =============================================================================
# GÖVDE GEOMETRİSİ (duruş/stabilite kontrolü için yardımcılar)
# =============================================================================
def _omuz_orta(lm) -> Tuple[float, float]:
    return ((lm[L.LEFT_SHOULDER.value].x + lm[L.RIGHT_SHOULDER.value].x) / 2,
            (lm[L.LEFT_SHOULDER.value].y + lm[L.RIGHT_SHOULDER.value].y) / 2)


def _kalca_orta(lm) -> Tuple[float, float]:
    return ((lm[L.LEFT_HIP.value].x + lm[L.RIGHT_HIP.value].x) / 2,
            (lm[L.LEFT_HIP.value].y + lm[L.RIGHT_HIP.value].y) / 2)


def govde_egim_derece(lm) -> float:
    """Kalça-orta → omuz-orta vektörünün dikeyle açısı (°). 0 = tam dik."""
    ox, oy = _omuz_orta(lm)
    kx, ky = _kalca_orta(lm)
    dx, dy = ox - kx, oy - ky
    if abs(dy) < 1e-6:
        return 90.0
    return math.degrees(math.atan(abs(dx) / abs(dy)))


def govde_boyu(lm) -> float:
    """Omuz-orta ile kalça-orta arası mesafe (normalize koordinat)."""
    ox, oy = _omuz_orta(lm)
    kx, ky = _kalca_orta(lm)
    return math.hypot(ox - kx, oy - ky)


class BaseAnalyzer:
    """Ortak arayüz."""
    def __init__(self, config: ExerciseConfig):
        self.config = config

    def analiz(self, aci: float, lm, taraf: str) -> FormAnalizi:
        raise NotImplementedError


# =============================================================================
# CURL — omuz-dirsek-bilek açısı
#   ~170° = kol tam açık (başlangıç)
#   ~40°  = biceps piki (tam curl)
# Duruş denetimi:
#   - Gövde dikeyden fazla eğilirse (kamburlaşma / geriye yatma) → risk
#   - Rep sırasında omuzlar yatayda belirgin salınırsa (momentum) → cheat
# =============================================================================
class CurlAnalyzer(BaseAnalyzer):
    def __init__(self, config: ExerciseConfig):
        super().__init__(config)
        self._egim_filtre = ZamanFiltresi(config.durus_min_kare,
                                          config.durus_birakma_kare)
        self._salinim_filtre = ZamanFiltresi(config.durus_min_kare,
                                             config.durus_birakma_kare)
        self._baz_omuz_x: Optional[float] = None  # rep başındaki omuz-orta x

    def analiz(self, aci: float, lm, taraf: str) -> FormAnalizi:
        idx = side_idx(taraf)

        # --- Duruş: gövde eğimi (zaman filtreli) ---
        egim = govde_egim_derece(lm)
        egim_riski = self._egim_filtre.guncelle(egim > self.config.govde_max_egim)

        # --- Cheat: omuz yatay salınımı (rep başı referanslı) ---
        # Kol açıkken (rep başı) omuz konumunu referans al; rep sırasında
        # gövde boyuna oranla sapma eşiği aşarsa "belden çalma" say.
        salinim_var = False
        if aci >= self.config.yukari_esik:
            self._baz_omuz_x = _omuz_orta(lm)[0]
        elif self._baz_omuz_x is not None:
            boy = max(1e-6, govde_boyu(lm))
            sapma = abs(_omuz_orta(lm)[0] - self._baz_omuz_x) / boy
            salinim_var = sapma > self.config.govde_salinim_esik
        salinim_riski = self._salinim_filtre.guncelle(salinim_var)

        if salinim_riski:
            return FormAnalizi("yanlis", "Yaralanma Riski: Belden çalıyorsun",
                               "Gövdeni sabit tut, sadece kolunu hareket ettir")
        if egim_riski:
            return FormAnalizi("yanlis", "Yaralanma Riski: Gövden eğik",
                               "Sırtını dik tut, göğsünü yukarıda tut")

        # Hata: dirsek gövdeden uzaklaşıyor mu? (omuz-dirsek x farkı)
        omuz_x = lm[idx["omuz"]].x
        dirsek_x = lm[idx["dirsek"]].x
        dirsek_sapma = abs(omuz_x - dirsek_x)
        if dirsek_sapma > 0.12:
            return FormAnalizi("yanlis", "Dirseği gövdene yaslan!",
                               "Dirsek dik hat üzerinde olmalı")

        # Faz bazlı mesaj
        if aci >= 160:
            return FormAnalizi("dogru", "Hazır - kaldırmaya başla", "")
        elif aci >= 120:
            return FormAnalizi("uyari", "Kaldırmaya devam", "Açı daralmalı")
        elif aci > 70:
            return FormAnalizi("uyari", "Biraz daha sık", "Zirveye yaklaş")
        elif aci > 40:
            return FormAnalizi("dogru", "Neredeyse piki yakala", "")
        else:
            return FormAnalizi("dogru", "Tam curl - muhteşem!", "Sıkıp 1sn tut")


# =============================================================================
# SQUAT — kalça-diz-ayak açısı
#   ~175° = dik duruş (başlangıç)
#   ~90°  = paralel squat
#   <90°  = ATG (ass-to-grass)
# =============================================================================
class SquatAnalyzer(BaseAnalyzer):
    def analiz(self, aci: float, lm, taraf: str) -> FormAnalizi:
        idx = side_idx(taraf)

        # Hata: diz parmak ucunu geçti mi? (x eksen karşılaştırma)
        diz_x  = lm[idx["diz"]].x
        ayak_x = lm[idx["ayak"]].x
        # Kameraya yan duruyoruz, x ekseninde farka bakabiliriz.
        # Sol bakış için diz_x < ayak_x, sağ için tersi olmalı
        diz_ileri = (diz_x - ayak_x) if taraf == "sag" else (ayak_x - diz_x)
        if aci < 140 and diz_ileri > 0.07:
            return FormAnalizi("yanlis", "Dizler parmak ucunu geciyor!",
                               "Kalcani daha geriye at")

        # Hata: gövde fazla öne mi eğilmiş? (omuz-kalça dikliği)
        omuz_y = lm[idx["omuz"]].y
        kalca_y = lm[idx["kalca"]].y
        omuz_x = lm[idx["omuz"]].x
        kalca_x = lm[idx["kalca"]].x
        # Dikeyden sapma: x farkı / y farkı → tanjant
        if abs(kalca_y - omuz_y) > 0.05:
            egim = abs(omuz_x - kalca_x) / abs(kalca_y - omuz_y)
            if aci < 140 and egim > 0.55:
                return FormAnalizi("uyari", "Govden cok one egiliyor",
                                   "Sirtini dik tut, gogsu yukari")

        # Faz bazlı mesaj
        if aci >= 165:
            return FormAnalizi("dogru", "Dik duris - hazir", "")
        elif aci >= 135:
            return FormAnalizi("uyari", "Inmeye devam et", "")
        elif aci >= 110:
            return FormAnalizi("uyari", "Biraz daha derin", "Paralele yaklas")
        elif aci >= 90:
            return FormAnalizi("dogru", "Paralel derinlik - iyi!", "")
        else:
            return FormAnalizi("dogru", "Tam derinlik - harika!", "Simdi kontrollu kalk")


# =============================================================================
# DEADLIFT — omuz-kalça-diz açısı (kalça menteşesi)
#   ~175° = dik duruş (kilit)
#   ~100-115° = iniş dip noktası
# Duruş denetimi:
#   - Sırt yuvarlanması (kamburlaşma): kulak-omuz-kalça açısı eşik altına
#     inerse omurga nötr hattan çıkmış demektir → risk
# =============================================================================
class DeadliftAnalyzer(BaseAnalyzer):
    def __init__(self, config: ExerciseConfig):
        super().__init__(config)
        self._sirt_filtre = ZamanFiltresi(config.durus_min_kare,
                                          config.durus_birakma_kare)

    def analiz(self, aci: float, lm, taraf: str) -> FormAnalizi:
        idx = side_idx(taraf)
        kulak = L.LEFT_EAR.value if taraf == "sol" else L.RIGHT_EAR.value

        # --- Sırt yuvarlanması (zaman filtreli) ---
        # Nötr omurgada baş, omuz-kalça hattının uzantısındadır (~165-180°).
        # Kamburlaşınca kulak öne düşer ve bu açı küçülür.
        sirt_aci = calculate_angle(get_xy(lm, kulak),
                                   get_xy(lm, idx["omuz"]),
                                   get_xy(lm, idx["kalca"]))
        kambur = self._sirt_filtre.guncelle(
            sirt_aci < self.config.sirt_yuvarlanma_esik)
        if kambur:
            return FormAnalizi("yanlis", "Yaralanma Riski: Sırtın yuvarlanıyor",
                               "Göğsünü aç, omurganı nötr tut")

        # Faz bazlı mesaj (kalça açısı)
        if aci >= 165:
            return FormAnalizi("dogru", "Dik duruş - kalçayı kilitle", "")
        elif aci >= 140:
            return FormAnalizi("uyari", "Kalçanı geriye it", "Sırt düz kalsın")
        elif aci >= 100:
            return FormAnalizi("dogru", "İyi derinlik - şimdi kalk",
                               "Topuktan it, sırt düz")
        else:
            return FormAnalizi("uyari", "Fazla derine inme",
                               "Bel nötrden çıkmasın")


# =============================================================================
# LATERAL RAISE — kalça-omuz-dirsek açısı
#   ~15°  = kol yanda (başlangıç)
#   ~90°  = omuz hizası (hedef)
#   >105° = çok yukarı (hata)
# =============================================================================
class LateralAnalyzer(BaseAnalyzer):
    """Lateral raise iki kolu aynı anda izler."""

    def __init__(self, config: ExerciseConfig):
        super().__init__(config)
        self._egim_filtre = ZamanFiltresi(config.durus_min_kare,
                                          config.durus_birakma_kare)

    def analiz(self, aci: float, lm, taraf: str) -> FormAnalizi:
        # Bu metod tek kol için kullanılır (tekil değerlendirme)
        if aci <= 25:
            return FormAnalizi("dogru", "Kol yanda - hazir", "")
        elif aci <= 65:
            return FormAnalizi("uyari", "Kaldirmaya devam", "Kontrollu yukari")
        elif aci <= 100:
            return FormAnalizi("dogru", "Omuz hizasi - tam kalkis!", "")
        elif aci <= 115:
            return FormAnalizi("uyari", "Biraz cok yuksek",
                               "Omuz hizasinin uzerine cikma")
        else:
            return FormAnalizi("yanlis", "Cok yukari!",
                               "Omuzlarin uzerine cikma")

    def simetri_analiz(self, aci_sol: float, aci_sag: float,
                       lm=None) -> FormAnalizi:
        """İki kol arası denge + gövde stabilitesi (frame başına bir kez çağrılır)."""
        # Gövde yana eğiliyor / momentumla sallanıyor mu? (zaman filtreli)
        if lm is not None:
            egim_riski = self._egim_filtre.guncelle(
                govde_egim_derece(lm) > self.config.govde_max_egim)
            if egim_riski:
                return FormAnalizi("yanlis", "Yaralanma Riski: Gövden sallanıyor",
                                   "Gövdeni sabit tut, gerekirse ağırlığı azalt")

        fark = abs(aci_sol - aci_sag)
        if fark <= 8:
            return FormAnalizi("dogru", "Dengeli", f"Fark: {fark:.0f} derece")
        elif fark <= 18:
            return FormAnalizi("uyari", f"Hafif asimetri: {fark:.0f} derece",
                               "Kollari birlikte kaldir")
        else:
            return FormAnalizi("yanlis", f"Asimetri: {fark:.0f} derece!",
                               "Kollar ayni anda hareket etmeli")


# =============================================================================
# FAKTÖRİ
# =============================================================================
def analyzer_olustur(config: ExerciseConfig) -> BaseAnalyzer:
    return {
        "curl":     CurlAnalyzer,
        "squat":    SquatAnalyzer,
        "deadlift": DeadliftAnalyzer,
        "lateral":  LateralAnalyzer,
    }[config.code](config)
