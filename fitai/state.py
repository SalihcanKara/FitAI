"""
state.py
────────
Hareket takibi durum makineleri:
  • EMAFilter         — açı sinyalini yumuşatır
  • ZamanFiltresi     — tek karelik ihlal gürültüsünü eler (debounce)
  • FazDedektoru      — hysteresis ile faz geçişi
  • FazRehberi        — fazı + ROM konumunu canlı rehber metnine çevirir
  • RepCounter        — tam döngü + form metrikleri (ROM, tempo)
  • FormScorer        — metriklerden 0-100 form skoru üretir
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from .config import ExerciseConfig


# =============================================================================
# EMA FİLTRE
# =============================================================================
class EMAFilter:
    """Üstel hareketli ortalama: titreşimi yumuşatır, gecikmeyi az tutar."""
    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.deger: Optional[float] = None

    def guncelle(self, yeni: float) -> float:
        self.deger = yeni if self.deger is None \
                     else self.alpha * yeni + (1 - self.alpha) * self.deger
        return self.deger

    def sifirla(self):
        self.deger = None


# =============================================================================
# ZAMAN FİLTRESİ (ihlal debounce)
# =============================================================================
class ZamanFiltresi:
    """
    Anlık ihlal sinyalini zamansal filtreler:
      - İhlal en az `min_kare` ardışık kare sürerse uyarı aktifleşir
        (tek karelik landmark gürültüsü uyarı tetiklemez).
      - Uyarı, en az `birakma_kare` ardışık temiz kare sonrası söner
        (mesajın titremesini önler).
    """
    def __init__(self, min_kare: int = 6, birakma_kare: int = 8):
        self.min_kare = min_kare
        self.birakma_kare = birakma_kare
        self._ihlal_sayac = 0
        self._temiz_sayac = 0
        self.aktif = False

    def guncelle(self, ihlal: bool) -> bool:
        if ihlal:
            self._ihlal_sayac += 1
            self._temiz_sayac = 0
            if self._ihlal_sayac >= self.min_kare:
                self.aktif = True
        else:
            self._temiz_sayac += 1
            self._ihlal_sayac = 0
            if self._temiz_sayac >= self.birakma_kare:
                self.aktif = False
        return self.aktif

    def sifirla(self):
        self._ihlal_sayac = 0
        self._temiz_sayac = 0
        self.aktif = False


# =============================================================================
# FAZ DEDEKTÖRÜ (hysteresis + debounce)
# =============================================================================
class FazDedektoru:
    """
    İki-durumlu hareket fazı ("yukari" / "asagi") takibi.
    Hysteresis: geçiş için farklı eşikler → salınım (bounce) önler.
    Debounce: geçiş için min ardışık kare → anlık gürültüyü önler.
    """
    def __init__(self, config: ExerciseConfig, min_kare: int = 4):
        self.config = config
        self.faz              = config.baslangic_faz
        self.bekleyen_faz     = None
        self.bekleyen_sayac   = 0
        self.min_kare         = min_kare
        self._onceki_faz      = config.baslangic_faz
        self._gerceklesen_gecis = False

    def guncelle(self, aci: float) -> str:
        self._gerceklesen_gecis = False

        if   self.faz == "yukari" and aci < self.config.asagi_esik:  hedef = "asagi"
        elif self.faz == "asagi"  and aci > self.config.yukari_esik: hedef = "yukari"
        else:
            self.bekleyen_faz = None
            self.bekleyen_sayac = 0
            return self.faz

        if hedef == self.bekleyen_faz:
            self.bekleyen_sayac += 1
        else:
            self.bekleyen_faz = hedef
            self.bekleyen_sayac = 1

        if self.bekleyen_sayac >= self.min_kare:
            self._onceki_faz = self.faz
            self.faz = hedef
            self.bekleyen_faz = None
            self.bekleyen_sayac = 0
            self._gerceklesen_gecis = True

        return self.faz

    @property
    def yeni_faza_gecildi(self) -> bool:
        """Son guncelle() çağrısında faz değişti mi?"""
        return self._gerceklesen_gecis

    @property
    def onceki_faz(self) -> str:
        return self._onceki_faz

    def sifirla(self):
        self.faz = self.config.baslangic_faz
        self._onceki_faz = self.config.baslangic_faz
        self.bekleyen_faz = None
        self.bekleyen_sayac = 0
        self._gerceklesen_gecis = False


# =============================================================================
# FAZ REHBERİ (salt-okunur canlı hareket yönlendirmesi)
# =============================================================================
class FazRehberi:
    """
    FazDedektoru'nun mevcut fazını ve güncel açıyı OKUYUP kullanıcıya
    "Yavaşça kaldır / Tam kapanış / Şimdi yavaşça indir" gibi canlı rehber
    metni üretir. Tekrar sayımına veya faz mantığına hiçbir etkisi yoktur.

    Yön: faz, son ulaşılan ROM ekstremini gösterir (hysteresis) → hareket
         daima DİĞER eksterme doğrudur. "yukari" fazının zirve mi dip mi
         olduğu config.konsantrik_yon ile belirlenir (curl'de açı azalırken
         kaldırılır → "yukari"=dip; deadlift'te açı artarken kalkılır →
         "yukari"=zirve).
    Konum: açının ideal_min_aci↔ideal_max_aci arasındaki normalize ilerlemesi
         (0=başlangıç/dip konumu, 1=zirve) üç dilime bölünür: dip/orta/zirve.
    Yön × konum → config.faz_rehber_metinleri'ndeki 6 aşamadan biri.
    Dilim sınırları egzersiz bazlıdır (config.rehber_dip_oran/zirve_oran).
    Metin, dilim sınırında titremesin diye aşama değişimi `min_kare`
    ardışık kare sürmeden uygulanmaz.
    """
    def __init__(self, config: ExerciseConfig, min_kare: int = 4,
                 tempo_ipucu: bool = True, hiz_esik: float = 160.0):
        self.config = config
        self.dip_oran = config.rehber_dip_oran
        self.zirve_oran = config.rehber_zirve_oran
        self.min_kare = min_kare
        self.tempo_ipucu = tempo_ipucu
        self.hiz_esik = hiz_esik

        self._asama: Optional[str] = None
        self._bekleyen: Optional[str] = None
        self._bekleyen_sayac = 0

        # Hız takibi ("Daha yavaş" ipucu için)
        self._son_aci: Optional[float] = None
        self._son_t: Optional[float] = None
        self._hiz_ema: float = 0.0

    def guncelle(self, faz: str, aci: float) -> str:
        cfg = self.config

        # --- Konum: normalize ROM ilerlemesi (0=dip, 1=zirve) ---
        oran = (aci - cfg.ideal_min_aci) / max(1.0, cfg.ideal_max_aci - cfg.ideal_min_aci)
        oran = min(1.0, max(0.0, oran))
        ilerleme = oran if cfg.konsantrik_yon == "artiyor" else 1.0 - oran
        konum = ("dip" if ilerleme <= self.dip_oran else
                 "zirve" if ilerleme >= self.zirve_oran else "orta")

        # --- Yön: son ulaşılan ekstrem zirve ise hareket inişe (eks) döner ---
        faz_zirvede = (faz == "yukari") == (cfg.konsantrik_yon == "artiyor")
        yon = "eks" if faz_zirvede else "kon"
        hedef_asama = f"{yon}_{konum}"

        # --- Birkaç-kare yumuşatma (debounce) ---
        if self._asama is None:
            self._asama = hedef_asama
        elif hedef_asama != self._asama:
            if hedef_asama == self._bekleyen:
                self._bekleyen_sayac += 1
            else:
                self._bekleyen = hedef_asama
                self._bekleyen_sayac = 1
            if self._bekleyen_sayac >= self.min_kare:
                self._asama = hedef_asama
                self._bekleyen = None
                self._bekleyen_sayac = 0
        else:
            self._bekleyen = None
            self._bekleyen_sayac = 0

        metin = cfg.faz_rehber_metinleri.get(self._asama, "")

        # --- Opsiyonel hız ipucu (°/sn EMA, sadece hareket ortasında) ---
        simdi = time.time()
        if self.tempo_ipucu:
            if self._son_aci is not None and self._son_t is not None:
                dt = simdi - self._son_t
                if dt > 1e-3:
                    hiz = abs(aci - self._son_aci) / dt
                    self._hiz_ema = 0.25 * hiz + 0.75 * self._hiz_ema
            if metin and self._asama.endswith("_orta") and self._hiz_ema > self.hiz_esik:
                metin += "  ·  Daha yavaş"
        self._son_aci, self._son_t = aci, simdi

        return metin

    def sifirla(self):
        self._asama = None
        self._bekleyen = None
        self._bekleyen_sayac = 0
        self._son_aci = None
        self._son_t = None
        self._hiz_ema = 0.0


# =============================================================================
# FORM SKORU
# =============================================================================
@dataclass
class RepMetrics:
    """Tek bir tekrarın tüm metrikleri."""
    sayi:              int
    min_aci:           float
    max_aci:           float
    rom:               float             # max - min
    konsantrik_sure:   float = 0.0       # kaldırma süresi (s)
    eksantrik_sure:    float = 0.0       # indirme süresi (s)
    rom_skoru:         float = 0.0       # 0-100
    tempo_skoru:       float = 0.0       # 0-100
    toplam_skoru:      float = 0.0       # 0-100
    gecerli:           bool  = True      # min ROM eşiği geçildi mi

    def __str__(self) -> str:
        return (f"Rep #{self.sayi}: ROM={self.rom:.0f}° "
                f"Tempo={self.konsantrik_sure:.1f}/{self.eksantrik_sure:.1f}s "
                f"Skor={self.toplam_skoru:.0f}")


class FormScorer:
    """RepMetrics → 0-100 form skoru."""

    # Ağırlıklar (toplam = 1.0)
    ROM_AGIRLIK   = 0.70
    TEMPO_AGIRLIK = 0.30

    def __init__(self, config: ExerciseConfig):
        self.config = config

    def puanla(self, m: RepMetrics) -> RepMetrics:
        # --- ROM skoru ---
        # İdeal ROM aralığına ne kadar yaklaşıldı?
        ideal_rom = abs(self.config.ideal_max_aci - self.config.ideal_min_aci)
        m.rom_skoru = max(0.0, min(100.0, 100.0 * m.rom / ideal_rom))

        # --- Tempo skoru ---
        # İdeal sürelerden sapmayı cezalandır
        ik = self.config.ideal_konsantrik_sure
        ie = self.config.ideal_eksantrik_sure
        # ±%50 sapma → tam skor, dışına çıktıkça düş
        k_hata = self._tempo_hata(m.konsantrik_sure, ik)
        e_hata = self._tempo_hata(m.eksantrik_sure,  ie)
        m.tempo_skoru = max(0.0, 100.0 - 50.0 * (k_hata + e_hata))

        # --- Toplam ---
        m.toplam_skoru = (
            self.ROM_AGIRLIK   * m.rom_skoru +
            self.TEMPO_AGIRLIK * m.tempo_skoru
        )
        return m

    @staticmethod
    def _tempo_hata(olcum: float, ideal: float) -> float:
        """0 = mükemmel, 1 = %100 sapma."""
        if ideal <= 0 or olcum <= 0:
            return 1.0
        return min(1.0, abs(olcum - ideal) / ideal)


# =============================================================================
# REP COUNTER  (faz + ROM + tempo birleşik takibi)
# =============================================================================
class RepCounter:
    """
    Tam döngü tekrar sayacı + tekrar başına metrik toplama.

    Döngü: baslangic_faz → karşı_faz → baslangic_faz  = 1 tekrar
    Her tekrar için:
      - min/max açı (ROM)
      - konsantrik & eksantrik süreler
      - form skoru
    """
    def __init__(self, config: ExerciseConfig):
        self.config = config
        self.scorer = FormScorer(config)

        self.count: int = 0
        self.gecersiz_count: int = 0         # ROM yetersiz (partial rep)
        self.karsi_faza_gitti: bool = False

        # Tekrar içi extremum takibi
        self._min_aci = float("+inf")
        self._max_aci = float("-inf")

        # Tempo takibi
        self._faz_giris_t: Optional[float] = None
        self._konsantrik_sure: float = 0.0
        self._eksantrik_sure:  float = 0.0

        self.gecmis: List[RepMetrics] = []
        self.son_metrik: Optional[RepMetrics] = None
        self._son_metrik_frame: int = -1
        self._frame: int = 0

    # ---------- ana güncelleme ----------
    def guncelle(self, faz: str, aci: float, dedektor: FazDedektoru) -> Optional[RepMetrics]:
        """
        Her frame'de çağır. Tekrar tamamlandığında RepMetrics döner, yoksa None.
        """
        self._frame += 1
        simdi = time.time()

        # İlk çağrıda zamanı başlat
        if self._faz_giris_t is None:
            self._faz_giris_t = simdi

        # ROM takibi
        if aci < self._min_aci: self._min_aci = aci
        if aci > self._max_aci: self._max_aci = aci

        # Faz geçişi? → konsantrik/eksantrik süresi
        if dedektor.yeni_faza_gecildi:
            gecen = simdi - self._faz_giris_t
            self._faz_giris_t = simdi
            # "yukari → asagi" ve "asagi → yukari" geçişlerini
            # konsantrik (kasılma) / eksantrik (uzama) olarak yorumla
            # Not: Egzersize göre başlangıç farklı olduğundan şöyle:
            #   baslangic_faz'tan uzaklaşmak = konsantrik
            #   baslangic_faz'a dönmek        = eksantrik
            if faz != self.config.baslangic_faz:
                self._konsantrik_sure = gecen
            else:
                self._eksantrik_sure  = gecen

        # Rep sayım mantığı (tam döngü)
        tamamlandi: Optional[RepMetrics] = None
        if faz != self.config.baslangic_faz:
            self.karsi_faza_gitti = True
        elif self.karsi_faza_gitti and faz == self.config.baslangic_faz:
            # Tam döngü kapandı
            rom = max(0.0, self._max_aci - self._min_aci)
            gecerli = rom >= self.config.min_rom_derece

            metrik = RepMetrics(
                sayi = self.count + 1 if gecerli else self.count,
                min_aci = self._min_aci if self._min_aci != float("+inf") else 0.0,
                max_aci = self._max_aci if self._max_aci != float("-inf") else 0.0,
                rom = rom,
                konsantrik_sure = self._konsantrik_sure,
                eksantrik_sure  = self._eksantrik_sure,
                gecerli = gecerli,
            )
            self.scorer.puanla(metrik)

            if gecerli:
                self.count += 1
                self.gecmis.append(metrik)
                self.son_metrik = metrik
                self._son_metrik_frame = self._frame
                tamamlandi = metrik
            else:
                self.gecersiz_count += 1

            # Tekrar için sıfırla
            self._min_aci = float("+inf")
            self._max_aci = float("-inf")
            self.karsi_faza_gitti = False
            self._konsantrik_sure = 0.0
            self._eksantrik_sure  = 0.0
            self._faz_giris_t = simdi

        return tamamlandi

    # ---------- bilgi ----------
    @property
    def ortalama_skor(self) -> float:
        if not self.gecmis: return 0.0
        return sum(m.toplam_skoru for m in self.gecmis) / len(self.gecmis)

    @property
    def son_skor(self) -> float:
        return self.son_metrik.toplam_skoru if self.son_metrik else 0.0

    @property
    def son_metrik_taze(self) -> bool:
        """Son metrik çok yeni mi? (UI'da 'yeni rep!' animasyonu için)"""
        return (self._frame - self._son_metrik_frame) < 45  # ~1.5 saniye @30fps

    def sifirla(self):
        self.count = 0
        self.gecersiz_count = 0
        self.karsi_faza_gitti = False
        self._min_aci = float("+inf")
        self._max_aci = float("-inf")
        self._faz_giris_t = None
        self._konsantrik_sure = 0.0
        self._eksantrik_sure  = 0.0
        self.gecmis.clear()
        self.son_metrik = None
        self._son_metrik_frame = -1
        self._frame = 0
