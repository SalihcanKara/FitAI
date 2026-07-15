"""
session.py
──────────
Antrenman akışı yönetimi:
  • SetTracker         — Set durumu (aktif / dinlenme / tamamlandı)
  • RestTimer          — Setler arası dinlenme sayacı
  • WorkoutSession     — Tek bir oturumun tüm verileri
  • SessionRecorder    — JSON'a kaydet/oku
"""
from __future__ import annotations
import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import List, Optional

from .config import ExerciseConfig
from .state import RepMetrics


# =============================================================================
# DURUMLAR
# =============================================================================
class SessionDurumu(Enum):
    """Genel oturum akışı."""
    HAZIRLIK  = "hazirlik"     # kullanıcı konuşlanıyor
    AKTIF     = "aktif"        # set devam ediyor
    DINLENME  = "dinlenme"     # setler arası dinlenme
    TAMAMLAND = "tamamlandi"   # tüm setler bitti


# =============================================================================
# DINLENME TIMER'I
# =============================================================================
class RestTimer:
    """Geri sayım sayacı. Duraklatılabilir ve atlanabilir."""
    def __init__(self):
        self.hedef_sure: float = 0.0
        self._baslangic: Optional[float] = None
        self._duraklat_bakiye: Optional[float] = None  # duraklatıldıysa kalan süre
        self.aktif: bool = False

    def baslat(self, saniye: int):
        self.hedef_sure = saniye
        self._baslangic = time.time()
        self._duraklat_bakiye = None
        self.aktif = True

    @property
    def kalan(self) -> float:
        if not self.aktif: return 0.0
        if self._duraklat_bakiye is not None: return self._duraklat_bakiye
        gecen = time.time() - self._baslangic
        return max(0.0, self.hedef_sure - gecen)

    @property
    def bitti(self) -> bool:
        return self.aktif and self.kalan <= 0

    @property
    def ilerleme(self) -> float:
        """0.0 (başlangıç) → 1.0 (bitiş)"""
        if self.hedef_sure <= 0: return 1.0
        return min(1.0, 1.0 - (self.kalan / self.hedef_sure))

    def duraklat(self):
        if self.aktif and self._duraklat_bakiye is None:
            self._duraklat_bakiye = self.kalan

    def devam_et(self):
        if self._duraklat_bakiye is not None:
            self.hedef_sure = self._duraklat_bakiye
            self._baslangic = time.time()
            self._duraklat_bakiye = None

    def atla(self):
        self._baslangic = time.time() - self.hedef_sure - 1
        self._duraklat_bakiye = None

    def durdur(self):
        self.aktif = False
        self._baslangic = None
        self._duraklat_bakiye = None


# =============================================================================
# SET ÖZETİ
# =============================================================================
@dataclass
class SetOzeti:
    """Tek bir setin sonuç verileri."""
    set_no: int
    hedef_tekrar: int
    yapilan_tekrar: int
    gecersiz_tekrar: int
    ortalama_skor: float
    sure: float                                # saniye
    tekrarlar: List[RepMetrics] = field(default_factory=list)


# =============================================================================
# WORKOUT SESSION — ana kontrolcü
# =============================================================================
class WorkoutSession:
    """
    Bir egzersiz için komple antrenman oturumu.
    Kullanım:
        ws = WorkoutSession(config, hedef_set=3, hedef_tekrar=10, dinlenme=60)
        ws.basla()
        ws.set_onayla(rep_counter)        # set bitince
        ws.sonraki_sete_gec()              # dinlenme bitince
        ...
        ws.bitir()
    """
    def __init__(self, config: ExerciseConfig,
                 hedef_set: int, hedef_tekrar: int, dinlenme_sn: int):
        self.config = config
        self.hedef_set = hedef_set
        self.hedef_tekrar = hedef_tekrar
        self.dinlenme_sn = dinlenme_sn

        self.durum: SessionDurumu = SessionDurumu.HAZIRLIK
        self.mevcut_set: int = 1               # 1-indexed (UI için)
        self.setler: List[SetOzeti] = []
        self.rest_timer = RestTimer()

        self._oturum_baslangic: Optional[float] = None
        self._set_baslangic:    Optional[float] = None
        self._bitis_zamani:     Optional[float] = None

    # ---------- akış kontrolü ----------
    def basla(self):
        """İlk seti başlat."""
        self._oturum_baslangic = time.time()
        self._set_baslangic    = time.time()
        self.durum = SessionDurumu.AKTIF

    def set_onayla(self, rep_count: int, gecersiz_count: int,
                   ort_skor: float, tekrarlar: List[RepMetrics]):
        """Aktif setin sonunda çağrılır. Dinlenmeye geçer veya bitirir."""
        if self.durum != SessionDurumu.AKTIF:
            return

        sure = time.time() - (self._set_baslangic or time.time())
        ozet = SetOzeti(
            set_no=self.mevcut_set,
            hedef_tekrar=self.hedef_tekrar,
            yapilan_tekrar=rep_count,
            gecersiz_tekrar=gecersiz_count,
            ortalama_skor=ort_skor,
            sure=sure,
            tekrarlar=list(tekrarlar),
        )
        self.setler.append(ozet)

        if self.mevcut_set >= self.hedef_set:
            self.bitir()
        else:
            self.durum = SessionDurumu.DINLENME
            self.rest_timer.baslat(self.dinlenme_sn)

    def sonraki_sete_gec(self):
        """Dinlenmeden sonraki sete geç."""
        if self.durum != SessionDurumu.DINLENME:
            return
        self.rest_timer.durdur()
        self.mevcut_set += 1
        self._set_baslangic = time.time()
        self.durum = SessionDurumu.AKTIF

    def bitir(self):
        self._bitis_zamani = time.time()
        self.rest_timer.durdur()
        self.durum = SessionDurumu.TAMAMLAND

    # ---------- bilgi ----------
    @property
    def toplam_sure(self) -> float:
        if not self._oturum_baslangic: return 0.0
        bitis = self._bitis_zamani or time.time()
        return bitis - self._oturum_baslangic

    @property
    def toplam_tekrar(self) -> int:
        return sum(s.yapilan_tekrar for s in self.setler)

    @property
    def genel_skor(self) -> float:
        if not self.setler: return 0.0
        toplam_rep = sum(s.yapilan_tekrar for s in self.setler)
        if toplam_rep == 0: return 0.0
        agirlikli = sum(s.ortalama_skor * s.yapilan_tekrar for s in self.setler)
        return agirlikli / toplam_rep

    # ---------- serileştirme ----------
    def json_dict(self) -> dict:
        return {
            "timestamp":       datetime.now().isoformat(),
            "egzersiz":        self.config.code,
            "egzersiz_adi":    self.config.name,
            "hedef_set":       self.hedef_set,
            "hedef_tekrar":    self.hedef_tekrar,
            "dinlenme_sn":     self.dinlenme_sn,
            "toplam_sure_sn":  round(self.toplam_sure, 1),
            "toplam_tekrar":   self.toplam_tekrar,
            "genel_skor":      round(self.genel_skor, 1),
            "setler": [
                {
                    "set_no":         s.set_no,
                    "yapilan":        s.yapilan_tekrar,
                    "gecersiz":       s.gecersiz_tekrar,
                    "ortalama_skor":  round(s.ortalama_skor, 1),
                    "sure_sn":        round(s.sure, 1),
                    "tekrarlar": [
                        {
                            "no":             m.sayi,
                            "rom":            round(m.rom, 1),
                            "konsantrik":     round(m.konsantrik_sure, 2),
                            "eksantrik":      round(m.eksantrik_sure, 2),
                            "skor":           round(m.toplam_skoru, 1),
                        }
                        for m in s.tekrarlar
                    ],
                }
                for s in self.setler
            ],
        }


# =============================================================================
# JSON GEÇMİŞİ
# =============================================================================
class SessionRecorder:
    """Tamamlanmış antrenmanları disk'e kaydet/oku."""

    def __init__(self, klasor: str = "sessions"):
        self.klasor = klasor
        os.makedirs(klasor, exist_ok=True)

    def kaydet(self, session: WorkoutSession) -> str:
        if session.durum != SessionDurumu.TAMAMLAND:
            session.bitir()
        dosya = os.path.join(
            self.klasor,
            f"{datetime.now():%Y%m%d_%H%M%S}_{session.config.code}.json"
        )
        with open(dosya, "w", encoding="utf-8") as f:
            json.dump(session.json_dict(), f, ensure_ascii=False, indent=2)
        return dosya

    def son_oturumlari_oku(self, n: int = 5) -> List[dict]:
        if not os.path.isdir(self.klasor): return []
        dosyalar = sorted(
            (f for f in os.listdir(self.klasor) if f.endswith(".json")),
            reverse=True,
        )[:n]
        sonuc = []
        for d in dosyalar:
            try:
                with open(os.path.join(self.klasor, d), encoding="utf-8") as f:
                    sonuc.append(json.load(f))
            except Exception:
                continue
        return sonuc
