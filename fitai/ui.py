"""
ui.py
─────
Tüm OpenCV/PIL çizim fonksiyonları. Mantık içermez, saf render.
Yazılar Pillow (PIL) ile çizilir → Türkçe karakterler düzgün + anti-aliased.
Renkler config.py'den gelir (premium navy/cyan/lime HUD teması).
"""
from __future__ import annotations
import math
import cv2
import numpy as np
from typing import List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from . import config as C
from .config import EXERCISES
from .pose_utils import SKELETON_EDGES, KEY_JOINTS


# =============================================================================
# FONT YÜKLEME (Türkçe destekli TTF + güvenli yedekler)
# =============================================================================
_FONT_CACHE: dict = {}
_FONT_PATHS = {
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"],
    "semibold": ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeui.ttf",
                 "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"],
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
}


def _font(size: int, weight: str = "regular"):
    key = (size, weight)
    f = _FONT_CACHE.get(key)
    if f is not None:
        return f
    for path in _FONT_PATHS.get(weight, _FONT_PATHS["regular"]):
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = f
            return f
        except Exception:
            continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _rgb(bgr):
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


_MEAS = ImageDraw.Draw(Image.new("RGB", (8, 8)))


def _measure(s: str, size: int, weight: str = "regular") -> Tuple[int, int]:
    f = _font(size, weight)
    try:
        b = _MEAS.textbbox((0, 0), s, font=f)
        return b[2] - b[0], b[3] - b[1]
    except Exception:
        return int(_MEAS.textlength(s, font=f)), size


# =============================================================================
# METİN OTURUMU — BGR ndarray'e PIL ile yazı yazıp geri yazar
# =============================================================================
class _T:
    def __init__(self, img):
        self.img = img
        self._pil = Image.fromarray(
            cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB))
        self._d = ImageDraw.Draw(self._pil)

    def text(self, x, y, s, size, color, weight="regular",
             center=False, right=False, shadow=True):
        font = _font(size, weight)
        x, y = int(x), int(y)
        if center or right:
            try:
                b = self._d.textbbox((0, 0), s, font=font)
                w = b[2] - b[0]
            except Exception:
                w = int(self._d.textlength(s, font=font))
            x = x - w // 2 if center else x - w
        if shadow:
            self._d.text((x + 1, y + 1), s, font=font, fill=(6, 8, 12))
        self._d.text((x, y), s, font=font, fill=_rgb(color))

    def commit(self):
        out = cv2.cvtColor(np.array(self._pil), cv2.COLOR_RGB2BGR)
        self.img[:] = out


# =============================================================================
# ŞEKİL YARDIMCILARI
# =============================================================================
def _round_rect(img, x1, y1, x2, y2, r, fill=None, border=None, thickness=1):
    x1, y1, x2, y2, r = int(x1), int(y1), int(x2), int(y2), int(r)
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    if fill is not None:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), fill, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), fill, -1)
        for cxp, cyp in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                         (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cxp, cyp), r, fill, -1, cv2.LINE_AA)
    if border is not None:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, border, thickness, cv2.LINE_AA)


def _scrim(img, x1, y1, x2, y2, color=(8, 9, 13), alpha=0.85):
    ov = img.copy()
    cv2.rectangle(ov, (int(x1), int(y1)), (int(x2), int(y2)), color, -1)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def _panel(img, x1, y1, x2, y2, r=12, fill=C.BG_CARD, border=C.BORDER_SUBTLE,
           alpha=1.0, accent=None):
    if alpha < 1.0:
        ov = img.copy()
        _round_rect(ov, x1, y1, x2, y2, r, fill=fill)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
    else:
        _round_rect(img, x1, y1, x2, y2, r, fill=fill)
    if border is not None:
        _round_rect(img, x1, y1, x2, y2, r, border=border, thickness=1)
    if accent is not None:
        cv2.line(img, (int(x1) + r, int(y1) + 1), (int(x2) - r, int(y1) + 1),
                 accent, 2, cv2.LINE_AA)


def _dim(color, f=0.45):
    return tuple(int(c * f) for c in color)


def _hbar(img, x, y, w, h, ratio, color, bg=C.BG_CARD):
    _round_rect(img, x, y, x + w, y + h, h // 2, fill=bg)
    fw = int(w * max(0.0, min(1.0, ratio)))
    if fw > h:
        _round_rect(img, x, y, x + fw, y + h, h // 2, fill=color)


def _gauge(img, cx, cy, R, ratio, color, track=C.BG_CARD,
           width=None, start=130, sweep=280):
    ratio = max(0.0, min(1.0, ratio))
    if width is None:
        width = max(7, int(R * 0.17))
    cx, cy, R = int(cx), int(cy), int(R)
    cv2.ellipse(img, (cx, cy), (R, R), 0, start, start + sweep, track, width, cv2.LINE_AA)
    end = start + int(sweep * ratio)
    if end > start:
        cv2.ellipse(img, (cx, cy), (R, R), 0, start, end, _dim(color, 0.5),
                    width + 7, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (R, R), 0, start, end, color, width, cv2.LINE_AA)


# =============================================================================
# İSKELET
# =============================================================================
def draw_skeleton(image, lm, w, h, vurgulu_eklem: Optional[int] = None):
    for a, b in SKELETON_EDGES:
        x1, y1 = int(lm[a].x * w), int(lm[a].y * h)
        x2, y2 = int(lm[b].x * w), int(lm[b].y * h)
        cv2.line(image, (x1, y1), (x2, y2), C.SKEL_BONE, 4, cv2.LINE_AA)
        cv2.line(image, (x1, y1), (x2, y2), C.STATE_INFO, 1, cv2.LINE_AA)
    for idx in KEY_JOINTS:
        cx, cy = int(lm[idx].x * w), int(lm[idx].y * h)
        if idx == vurgulu_eklem:
            cv2.circle(image, (cx, cy), 12, _dim(C.STATE_INFO, 0.4), -1, cv2.LINE_AA)
            cv2.circle(image, (cx, cy), 6, C.SKEL_JOINT, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, (cx, cy), 5, C.SKEL_JOINT, -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 6 if idx == vurgulu_eklem else 5,
                   (24, 28, 34), 1, cv2.LINE_AA)


def draw_angle_badge(image, x, y, aci: float, durum: str):
    s = f"{int(aci)}°"
    col = C.durum_rengi(durum)
    tw, th = _measure(s, 19, "bold")
    pad = 8
    x1, y1 = int(x - tw / 2 - pad), int(y - th - pad)
    x2, y2 = int(x + tw / 2 + pad), int(y + pad)
    ov = image.copy()
    _round_rect(ov, x1, y1, x2, y2, 7, fill=(16, 20, 28))
    cv2.addWeighted(ov, 0.82, image, 0.18, 0, image)
    _round_rect(image, x1, y1, x2, y2, 7, border=col, thickness=1)
    T = _T(image)
    T.text((x1 + x2) // 2, y1 + (y2 - y1 - th) // 2, s, 19, col,
           weight="bold", center=True, shadow=False)
    T.commit()


# =============================================================================
# CANVAS
# =============================================================================
def canvas_olustur(image, sidebar_w: int):
    h, w = image.shape[:2]
    canvas = np.zeros((h, w + sidebar_w, 3), dtype=np.uint8)
    canvas[:] = C.BG_DARK
    canvas[0:h, 0:w] = image
    cv2.rectangle(canvas, (w, 0), (w + sidebar_w, h), C.BG_PANEL, -1)
    cv2.line(canvas, (w, 0), (w, h), C.BORDER_LIGHT, 1, cv2.LINE_AA)
    cv2.line(canvas, (w + 1, 0), (w + 1, 150), C.STATE_INFO, 2, cv2.LINE_AA)
    return canvas, h, w


# =============================================================================
# RİSK ROZETİ (form yanlışken kamera üstünde)
# =============================================================================
def _risk_mesaj_sadelestir(s: str) -> str:
    """'Yaralanma Riski:' önekini temizler (rozet başlığıyla tekrarlanmasın)."""
    s = (s or "").strip()
    if s.lower().startswith("yaralanma riski"):
        s = s[len("yaralanma riski"):].lstrip(" :!-").strip()
        if s:
            s = s[0].upper() + s[1:]
    return s


def draw_risk_badge(image, analiz):
    """
    İki katlı risk rozeti: kırmızı başlık bandı (NEYİN yanlış olduğu başlığı)
    + koyu gövdede analiz.mesaj (sorun) ve analiz.ipucu (NASIL düzeltilir).
    mesaj/ipucu boşsa yalnızca başlık bandı çizilir (eski tek satırlı hal).
    """
    label = "Yaralanma Riski"
    mesaj = _risk_mesaj_sadelestir(getattr(analiz, "mesaj", "") or "")
    ipucu = (getattr(analiz, "ipucu", "") or "").strip()

    h, w = image.shape[:2]
    hdr = 36
    tw, th = _measure(label, 16, "bold")

    satirlar = []  # (metin, punto, renk, weight)
    if mesaj:
        satirlar.append((mesaj, 14, C.TEXT_PRIMARY, "semibold"))
    if ipucu:
        satirlar.append((ipucu, 12, C.STATE_WARN, "regular"))

    # Genişlik: başlık ve satırların en genişi (kamerayı kaplamasın diye sınırlı)
    bw = tw + 56
    for s, size, _c, wt in satirlar:
        sw, _ = _measure(s, size, wt)
        bw = max(bw, sw + 32)
    bw = min(bw, int(w * 0.46))

    # Yükseklik: başlık bandı + içerik satırları
    bh = hdr
    if satirlar:
        bh += 8
        for _s, size, _c, _w in satirlar:
            bh += size + 8

    x2 = w - 14
    x1 = x2 - bw
    y1 = 12
    y2 = y1 + bh

    if satirlar:
        # Gövde: yarı saydam koyu panel (görüntüyü tamamen kapatmaz)
        ov = image.copy()
        _round_rect(ov, x1, y1, x2, y2, 10, fill=(16, 20, 28))
        cv2.addWeighted(ov, 0.85, image, 0.15, 0, image)
    # Başlık bandı: kırmızı (alt köşeleri gövdeye düz birleşir)
    ov = image.copy()
    _round_rect(ov, x1, y1, x2, y1 + hdr, 10, fill=C.STATE_BAD)
    if satirlar:
        cv2.rectangle(ov, (x1, y1 + hdr // 2), (x2, y1 + hdr), C.STATE_BAD, -1)
    cv2.addWeighted(ov, 0.92, image, 0.08, 0, image)
    _round_rect(image, x1, y1, x2, y2, 10, border=(255, 255, 255), thickness=1)

    # uyarı üçgeni
    tx = x1 + 22
    cyc = y1 + hdr // 2
    pts = np.array([[tx, cyc - 9], [tx - 10, cyc + 8], [tx + 10, cyc + 8]], np.int32)
    cv2.fillConvexPoly(image, pts, (255, 255, 255), cv2.LINE_AA)
    cv2.rectangle(image, (tx - 1, cyc - 3), (tx + 1, cyc + 3), C.STATE_BAD, -1)
    cv2.circle(image, (tx, cyc + 5), 1, C.STATE_BAD, -1)

    T = _T(image)
    T.text(x1 + 40, y1 + (hdr - th) // 2 - 1, label, 16, (255, 255, 255),
           weight="bold", shadow=False)
    yy = y1 + hdr + 6
    for s, size, renk, wt in satirlar:
        T.text(x1 + 16, yy, s, size, renk, weight=wt, shadow=False)
        yy += size + 8
    T.commit()


# =============================================================================
# SIDEBAR — premium HUD
# =============================================================================
def draw_sidebar(canvas, cam_w: int, sidebar_w: int, h: int,
                 session, rep_counter, analiz, aci,
                 aci_label: str = "ACI",
                 extra_satirlar: Optional[List[Tuple[str, str, str]]] = None):
    X = cam_w + 24
    W = sidebar_w - 48
    R = X + W
    cfg = session.config
    ops = []  # (x,y,s,size,color,kwargs)

    def put(x, y, s, size, color, **k):
        ops.append((x, y, s, size, color, k))

    # ---- Başlık ----
    put(X, 22, "Fit", 26, C.TEXT_PRIMARY, weight="bold")
    fw, _ = _measure("Fit", 26, "bold")
    put(X + fw, 22, "AI", 26, C.STATE_INFO, weight="bold")
    put(X, 56, cfg.name.upper(), 12, C.TEXT_MUTED, weight="semibold")
    cv2.line(canvas, (X, 80), (R, 80), C.BORDER_SUBTLE, 1, cv2.LINE_AA)

    cy = 96
    # ---- SET + TEKRAR satırı ----
    put(X, cy, "SET", 11, C.TEXT_MUTED, weight="semibold")
    put(R, cy, f"{session.mevcut_set}/{session.hedef_set}", 15,
        C.TEXT_PRIMARY, weight="bold", right=True)
    cy += 24
    tamamlanan = len(session.setler)
    for i in range(session.hedef_set):
        px = X + 9 + i * 22
        if i < tamamlanan:
            cv2.circle(canvas, (px, cy), 7, C.STATE_GOOD, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (px, cy), 7, C.BG_CARD, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, cy), 7, C.BORDER_LIGHT, 1, cv2.LINE_AA)
    cy += 26

    put(X, cy, "TEKRAR", 11, C.TEXT_MUTED, weight="semibold")
    put(R, cy, f"{rep_counter.count}/{session.hedef_tekrar}", 15,
        C.TEXT_PRIMARY, weight="bold", right=True)
    cy += 22
    oran = min(1.0, rep_counter.count / max(1, session.hedef_tekrar))
    _hbar(canvas, X, cy, W, 9, oran, C.STATE_GOOD)
    cy += 24

    if getattr(rep_counter, "gecersiz_count", 0) > 0:
        put(X, cy, f"Kısmi tekrar: {rep_counter.gecersiz_count}", 11,
            C.STATE_WARN, weight="semibold")
        cy += 18

    # ---- GAUGE (canlı açı) ----
    cy += 6
    gcx = X + W // 2
    gR = 58
    gcy = cy + gR + 4
    col = C.durum_rengi(analiz.durum) if analiz else C.STATE_INFO
    if aci is not None:
        lo, hi = cfg.ideal_min_aci, cfg.ideal_max_aci
        ratio = (aci - lo) / max(1.0, (hi - lo))
        _gauge(canvas, gcx, gcy, gR, ratio, col)
        put(gcx, gcy - 20, f"{int(aci)}°", 38, col, weight="bold", center=True)
        put(gcx, gcy + 20, aci_label.upper(), 10, C.TEXT_MUTED,
            weight="semibold", center=True)
    else:
        _gauge(canvas, gcx, gcy, gR, 0.0, C.TEXT_MUTED)
        put(gcx, gcy - 12, "—", 30, C.TEXT_MUTED, weight="bold", center=True)
    cy = gcy + gR + 14

    # ---- 3 bilgi kartı (poster HUD paneli): Form Skoru / Açı / Form Onayı ----
    def info_row(y, key, val, val_col):
        _panel(canvas, X, y, R, y + 34, r=9, fill=C.BG_CARD,
               border=C.BORDER_SUBTLE)
        put(X + 14, y + 9, key, 12, C.TEXT_SECONDARY, weight="semibold")
        put(R - 14, y + 7, val, 16, val_col, weight="bold", right=True)
        return y + 42

    skor = int(getattr(rep_counter, "ortalama_skor", 0))
    skor_col = (C.STATE_GOOD if skor >= 80 else C.STATE_WARN if skor >= 60
                else C.STATE_BAD if skor > 0 else C.TEXT_MUTED)
    cy = info_row(cy, "Form Skoru", f"%{skor}", skor_col)

    aci_txt = f"{int(aci)}" if aci is not None else "—"
    cy = info_row(cy, "Açı", aci_txt, C.STATE_INFO)

    onay_txt = C.durum_onay_etiketi(analiz.durum) if analiz else "—"
    cy = info_row(cy, "Form Onayı", onay_txt, col)

    # ---- Form mesajı ----
    if analiz:
        cv2.line(canvas, (X, cy + 2), (R, cy + 2), C.BORDER_SUBTLE, 1, cv2.LINE_AA)
        cy += 14
        cv2.circle(canvas, (X + 6, cy + 8), 5, col, -1, cv2.LINE_AA)
        put(X + 20, cy, analiz.mesaj, 13, C.TEXT_PRIMARY, weight="semibold")
        cy += 22
        if getattr(analiz, "ipucu", ""):
            put(X + 20, cy, analiz.ipucu, 11, C.TEXT_MUTED)
            cy += 18

    # ---- Ekstra satırlar (örn. lateral simetri) ----
    if extra_satirlar:
        cy += 6
        for baslik, deger, durum in extra_satirlar:
            put(X, cy, baslik.upper(), 10, C.TEXT_MUTED, weight="semibold")
            put(R - 18, cy, deger, 12, C.TEXT_PRIMARY, weight="bold", right=True)
            cv2.circle(canvas, (R - 6, cy + 6), 5, C.durum_rengi(durum), -1, cv2.LINE_AA)
            cy += 20

    # ---- Son rep ROM + tempo ----
    son = getattr(rep_counter, "son_metrik", None)
    if son:
        cy += 6
        cv2.line(canvas, (X, cy), (R, cy), C.BORDER_SUBTLE, 1, cv2.LINE_AA)
        cy += 12
        put(X, cy, "SON REP", 10, C.TEXT_MUTED, weight="semibold")
        cy += 18
        put(X, cy, f"ROM {int(son.rom)}°  ·  Kalkış {son.konsantrik_sure:.1f}s"
                   f"  ·  İniş {son.eksantrik_sure:.1f}s", 12, C.TEXT_SECONDARY)

    # ---- Alt kontroller ----
    put(X, h - 26, "[M] Menü   [P] Duraklat   [Q] Çıkış", 11, C.TEXT_MUTED)

    T = _T(canvas)
    for x, y, s, size, color, k in ops:
        T.text(x, y, s, size, color, **k)
    T.commit()


# =============================================================================
# DURUŞ UYARISI
# =============================================================================
def draw_stance_warning(image, config):
    h, w = image.shape[:2]
    cy = h // 2
    _scrim(image, 0, cy - 56, w, cy + 56, color=(10, 14, 22), alpha=0.78)
    cv2.line(image, (0, cy - 56), (w, cy - 56), C.STATE_INFO, 2, cv2.LINE_AA)
    cv2.line(image, (0, cy + 56), (w, cy + 56), C.STATE_INFO, 2, cv2.LINE_AA)
    yon = "YAN" if config.stance == "yan" else "ÖN"
    T = _T(image)
    T.text(w // 2, cy - 36, f"Kameraya {yon} durun", 30, C.STATE_INFO,
           weight="bold", center=True)
    T.text(w // 2, cy + 8, config.aciklama, 16, C.TEXT_SECONDARY, center=True)
    T.commit()


# =============================================================================
# DİNLENME OVERLAY
# =============================================================================
def draw_rest_overlay(canvas, cam_w: int, h: int, session):
    t = session.rest_timer
    if not t.aktif:
        return
    cx, cy = cam_w // 2, h // 2
    _scrim(canvas, 0, 0, cam_w, h, color=(6, 8, 12), alpha=0.82)

    col = (C.STATE_GOOD if t.ilerleme > 0.66 else
           C.STATE_WARN if t.ilerleme > 0.33 else C.STATE_BAD)
    _gauge(canvas, cx, cy, 100, t.ilerleme, col, start=-90, sweep=360, width=8)

    kalan = int(t.kalan + 0.99)
    mm, ss = divmod(kalan, 60)
    ops = _T(canvas)
    ops.text(cx, cy - 150, f"SET {len(session.setler)} TAMAMLANDI", 24,
             C.STATE_GOOD, weight="bold", center=True)
    if session.setler:
        s = session.setler[-1]
        ops.text(cx, cy - 116, f"{s.yapilan_tekrar}/{s.hedef_tekrar} tekrar   ·   "
                 f"Skor {int(s.ortalama_skor)}", 14, C.TEXT_SECONDARY, center=True)
    ops.text(cx, cy - 34, f"{mm:02d}:{ss:02d}", 52, C.TEXT_PRIMARY,
             weight="bold", center=True)
    ops.text(cx, cy + 34, "DİNLENME", 12, C.TEXT_MUTED, weight="semibold", center=True)
    sonraki = len(session.setler) + 1
    ops.text(cx, cy + 120, f"Sıradaki: Set {sonraki}/{session.hedef_set}  ·  "
             f"{session.hedef_tekrar} tekrar", 15, C.STATE_INFO, center=True)
    ops.text(cx, cy + 168, "[SPACE] Atla    [P] Duraklat    [M] Menü", 13,
             C.TEXT_MUTED, center=True)
    ops.commit()


# =============================================================================
# SESSION SUMMARY
# =============================================================================
def draw_session_summary(canvas, cam_w: int, h: int, session,
                         kaydedildi_mesaji: Optional[str] = None):
    cx = cam_w // 2
    _scrim(canvas, 0, 0, cam_w, h, color=(6, 8, 12), alpha=0.9)

    y = 56
    kartlar = [
        ("SÜRE", _format_sure(session.toplam_sure), C.STATE_INFO),
        ("TOPLAM REP", str(session.toplam_tekrar), C.STATE_GOOD),
        ("GENEL SKOR", f"{int(session.genel_skor)}", C.STATE_ACCENT),
    ]
    kart_w, kart_h, gap = 132, 92, 18
    toplam = kart_w * 3 + gap * 2
    x0 = cx - toplam // 2
    for i, (etk, deg, renk) in enumerate(kartlar):
        kx = x0 + i * (kart_w + gap)
        ky = 150
        _panel(canvas, kx, ky, kx + kart_w, ky + kart_h, r=12,
               fill=C.BG_CARD, border=C.BORDER_LIGHT, accent=renk)

    ops = _T(canvas)
    ops.text(cx, y, "ANTRENMAN TAMAMLANDI", 30, C.STATE_ACCENT, weight="bold", center=True)
    ops.text(cx, y + 38, session.config.name, 16, C.TEXT_SECONDARY, center=True)
    for i, (etk, deg, renk) in enumerate(kartlar):
        kx = x0 + i * (kart_w + gap) + kart_w // 2
        ops.text(kx, 164, etk, 11, C.TEXT_MUTED, weight="semibold", center=True)
        ops.text(kx, 188, deg, 34, renk, weight="bold", center=True)

    yy = 150 + kart_h + 34
    ops.text(cx, yy, "SET DETAYLARI", 13, C.TEXT_SECONDARY, weight="semibold", center=True)
    yy += 26
    for s in session.setler:
        sc = (C.STATE_GOOD if s.ortalama_skor >= 80 else
              C.STATE_WARN if s.ortalama_skor >= 60 else C.STATE_BAD)
        ops.text(cx, yy, f"Set {s.set_no}:  {s.yapilan_tekrar}/{s.hedef_tekrar} rep"
                 f"   ·   {int(s.ortalama_skor)} skor   ·   {_format_sure(s.sure)}",
                 14, sc, center=True)
        yy += 24
    if kaydedildi_mesaji:
        yy += 10
        ops.text(cx, yy, kaydedildi_mesaji, 13, C.STATE_GOOD, center=True)
    ops.text(cx, h - 44, "[S] Kaydet     [M] Menü     [Q] Çıkış", 15,
             C.TEXT_PRIMARY, center=True)
    ops.commit()


# =============================================================================
# MENÜ
# =============================================================================
_MENU_BG_CACHE: dict = {}


def _menu_arkaplan(h: int, w: int):
    """Temiz koyu navy dikey degrade zemin (şekle göre önbelleklenir)."""
    bg = _MENU_BG_CACHE.get((h, w))
    if bg is None:
        ust = np.array(C.BG_DARK, dtype=np.float32) * 0.55
        alt = np.array(C.BG_DARK, dtype=np.float32) * 1.65
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = ust[None, :] * (1 - t) + alt[None, :] * t        # (h, 3)
        bg = np.clip(grad, 0, 255).astype(np.uint8)[:, None, :].repeat(w, axis=1)
        _MENU_BG_CACHE[(h, w)] = bg
    return bg.copy()


def draw_menu(frame, secili_idx: int, sets: dict, reps: dict, rest: dict,
              son_oturumlar: List[dict] = None):
    h, w = frame.shape[:2]
    cx = w // 2

    # Canlı önizleme karesini, zemin basılmadan ÖNCE kameradan kopyala
    pw = max(160, w // 5)
    ph = pw * 3 // 4
    preview = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)

    # Ham kamera yerine temiz koyu degrade zemin
    frame[:] = _menu_arkaplan(h, w)

    # --- Canlı kamera önizleme penceresi (sağ üst, yuvarlak köşeli) ---
    px2, py1 = w - 24, 24
    px1, py2 = px2 - pw, py1 + ph
    maske = np.zeros((ph, pw, 3), np.uint8)
    _round_rect(maske, 0, 0, pw - 1, ph - 1, 12, fill=(255, 255, 255))
    bolge = frame[py1:py2, px1:px2]
    frame[py1:py2, px1:px2] = np.where(maske > 0, preview, bolge)
    _round_rect(frame, px1 - 1, py1 - 1, px2 + 1, py2 + 1, 12,
                border=C.BORDER_LIGHT, thickness=1)
    cv2.line(frame, (px1 + 12, py1), (px2 - 12, py1), C.STATE_INFO, 2, cv2.LINE_AA)
    _round_rect(frame, px1 + 8, py1 + 8, px1 + 78, py1 + 28, 6, fill=(16, 20, 28))
    cv2.circle(frame, (px1 + 20, py1 + 18), 4, C.STATE_BAD, -1, cv2.LINE_AA)

    kart_w = min(580, w - 80)
    kart_h = 74
    kx = cx - kart_w // 2
    kodlar = list(EXERCISES.keys())
    y0 = max(150, py2 + 30)

    # şekiller
    for i, kod in enumerate(kodlar):
        ky = y0 + i * (kart_h + 12)
        secili = (i == secili_idx)
        _panel(frame, kx, ky, kx + kart_w, ky + kart_h, r=12,
               fill=C.BG_CARD if secili else C.BG_PANEL,
               border=C.STATE_INFO if secili else C.BORDER_SUBTLE,
               accent=C.STATE_INFO if secili else None)
        if secili:
            cv2.line(frame, (kx, ky + 12), (kx, ky + kart_h - 12), C.STATE_INFO, 3, cv2.LINE_AA)

    ops = _T(frame)
    # canlı önizleme çipi
    ops.text(px1 + 30, py1 + 10, "CANLI", 11, C.TEXT_PRIMARY, weight="semibold")
    # başlık (FitAI ortalı, iki renk)
    fw, _ = _measure("Fit", 44, "bold")
    aw, _ = _measure("AI", 44, "bold")
    tot = fw + aw
    bx = cx - tot // 2
    ops.text(bx, 40, "Fit", 44, C.TEXT_PRIMARY, weight="bold")
    ops.text(bx + fw, 40, "AI", 44, C.STATE_INFO, weight="bold")
    ops.text(cx, 96, "Yapay Zekâ Destekli Egzersiz Asistanı", 15,
             C.TEXT_SECONDARY, center=True)
    ops.text(cx, 122, "[↑/↓] veya [1-3] seç   ·   [+/-] set   [ [ / ] ] tekrar"
             "   ·   [ , / . ] dinlenme", 11, C.TEXT_MUTED, center=True)

    for i, kod in enumerate(kodlar):
        cfg = EXERCISES[kod]
        ky = y0 + i * (kart_h + 12)
        secili = (i == secili_idx)
        num_col = C.STATE_INFO if secili else C.TEXT_SECONDARY
        ops.text(kx + 22, ky + 20, str(i + 1), 30, num_col, weight="bold")
        ops.text(kx + 66, ky + 14, cfg.name, 19, C.TEXT_PRIMARY, weight="bold")
        stance = "Kameraya yan durun" if cfg.stance == "yan" else "Kameraya ön durun"
        ops.text(kx + 66, ky + 44, stance, 12, C.TEXT_MUTED)
        ax = kx + kart_w - 150
        gc = C.STATE_GOOD if secili else C.TEXT_PRIMARY
        ops.text(ax, ky + 12, f"{sets[kod]} set", 13, gc, weight="semibold")
        ops.text(ax, ky + 30, f"{reps[kod]} tekrar", 13, gc, weight="semibold")
        ops.text(ax, ky + 48, f"{rest[kod]}s dinlenme", 12, C.TEXT_MUTED)

    y = y0 + len(kodlar) * (kart_h + 12) + 18
    if son_oturumlar:
        ops.text(cx, y, "SON ANTRENMANLAR", 12, C.TEXT_SECONDARY,
                 weight="semibold", center=True)
        y += 22
        for s in son_oturumlar[:3]:
            try:
                ts = s.get("timestamp", "")[:16].replace("T", " ")
                ops.text(cx, y, f"{ts}  ·  {s.get('egzersiz_adi', '-')}  ·  "
                         f"{s.get('toplam_tekrar', 0)} rep  ·  skor "
                         f"{int(s.get('genel_skor', 0))}", 12, C.TEXT_MUTED, center=True)
                y += 18
            except Exception:
                pass
    ops.text(cx, h - 32, "[Enter] Başla     [Q] Çıkış", 15, C.STATE_INFO, center=True)
    ops.commit()


# =============================================================================
# DURAKLAT
# =============================================================================
def draw_pause_overlay(canvas, cam_w: int, h: int):
    cx, cy = cam_w // 2, h // 2
    _scrim(canvas, 0, 0, cam_w, h, color=(6, 8, 12), alpha=0.72)
    T = _T(canvas)
    T.text(cx, cy - 22, "DURAKLATILDI", 34, C.STATE_WARN, weight="bold", center=True)
    T.text(cx, cy + 22, "[P] Devam et     [M] Menü", 15, C.TEXT_SECONDARY, center=True)
    T.commit()


# =============================================================================
# REP TAMAMLAMA PULSE
# =============================================================================
def draw_rep_pulse(image, rep_count: int, son_metrik):
    if son_metrik is None:
        return
    h, w = image.shape[:2]
    s = f"+1   Skor {int(son_metrik.toplam_skoru)}"
    tw, th = _measure(s, 18, "bold")
    col = (C.STATE_GOOD if son_metrik.toplam_skoru >= 80 else
           C.STATE_WARN if son_metrik.toplam_skoru >= 60 else C.STATE_BAD)
    pad = 14
    cx = w // 2
    x1, y1 = cx - tw // 2 - pad, 12
    x2, y2 = cx + tw // 2 + pad, 12 + th + pad
    ov = image.copy()
    _round_rect(ov, x1, y1, x2, y2, 9, fill=col)
    cv2.addWeighted(ov, 0.85, image, 0.15, 0, image)
    _round_rect(image, x1, y1, x2, y2, 9, border=(255, 255, 255), thickness=1)
    T = _T(image)
    T.text(cx, y1 + (y2 - y1 - th) // 2, s, 18, (16, 22, 16),
           weight="bold", center=True, shadow=False)
    T.commit()


# =============================================================================
# CANLI FAZ REHBERİ (kamera alt-ortası, sakin cyan şerit)
# =============================================================================
def draw_faz_rehberi(image, metin: str):
    """
    Hareket yönlendirme şeridi. Alt-orta konumdadır; rep pulse (üst-orta),
    risk rozeti (üst-sağ) ve duruş uyarısı (orta bant) ile çakışmaz.
    """
    if not metin:
        return
    h, w = image.shape[:2]
    tw, th = _measure(metin, 20, "semibold")
    pad_x, pad_y = 26, 12
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    cx = w // 2
    x1, y1 = cx - bw // 2, h - bh - 18
    x2, y2 = cx + bw // 2, h - 18
    ov = image.copy()
    _round_rect(ov, x1, y1, x2, y2, 12, fill=(16, 20, 28))
    cv2.addWeighted(ov, 0.78, image, 0.22, 0, image)
    _round_rect(image, x1, y1, x2, y2, 12, border=_dim(C.STATE_INFO, 0.8),
                thickness=1)
    cv2.circle(image, (x1 + 16, (y1 + y2) // 2), 4, C.STATE_INFO, -1, cv2.LINE_AA)
    T = _T(image)
    T.text(cx + 6, y1 + pad_y - 2, metin, 20, C.STATE_INFO,
           weight="semibold", center=True, shadow=False)
    T.commit()


# =============================================================================
# ÜST BANNER + risk rozeti
# =============================================================================
def draw_header(image, session, analiz=None):
    h, w = image.shape[:2]
    _scrim(image, 0, 0, w, 46, color=(10, 13, 19), alpha=0.55)
    cv2.line(image, (0, 46), (w, 46), C.BORDER_SUBTLE, 1, cv2.LINE_AA)
    T = _T(image)
    T.text(14, 11, "FitAI", 22, C.STATE_INFO, weight="bold")
    fw, _ = _measure("FitAI", 22, "bold")
    T.text(14 + fw + 10, 15, f"·  {session.config.name}", 15,
           C.TEXT_SECONDARY, weight="semibold")
    T.commit()
    if analiz is not None and getattr(analiz, "durum", None) == "yanlis":
        draw_risk_badge(image, analiz)


# =============================================================================
# YARDIMCI
# =============================================================================
def _format_sure(saniye: float) -> str:
    mm = int(saniye) // 60
    ss = int(saniye) % 60
    return f"{mm}:{ss:02d}"
