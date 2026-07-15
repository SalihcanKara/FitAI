"""
main.py
───────
FitAI — ana giriş noktası.

Çalıştırmak için:
    python main.py
"""
from __future__ import annotations
import os
import sys
import urllib.request
from enum import Enum
from typing import Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe import ImageFormat
from mediapipe.tasks import python
from mediapipe.tasks.python import vision as mp_vision

from fitai import config as C
from fitai.config import EXERCISES, AppSettings, MODEL_PATH, MODEL_URL
from fitai.pose_utils import (
    calculate_angle, get_xyz, get_xy, check_stance, get_active_side,
    side_idx, L,
)
from fitai.state import EMAFilter, FazDedektoru, FazRehberi, RepCounter
from fitai.analyzer import analyzer_olustur, FormAnalizi, LateralAnalyzer
from fitai.session import WorkoutSession, SessionDurumu, SessionRecorder
from fitai import ui


# =============================================================================
# UYGULAMA DURUMU
# =============================================================================
class AppState(Enum):
    MENU    = "menu"
    WORKOUT = "workout"
    SUMMARY = "summary"


# =============================================================================
# MODEL İNDİRME
# =============================================================================
def model_hazirla():
    if os.path.exists(MODEL_PATH):
        return
    print("Model indiriliyor, lutfen bekleyin...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model indirildi!")
    except Exception as e:
        print(f"HATA: Model indirilemedi: {e}")
        sys.exit(1)


# =============================================================================
# UYGULAMA
# =============================================================================
class FitAIApp:
    WINDOW_NAME = "FitAI"

    def __init__(self):
        self.settings = AppSettings()

        # Kullanıcı ayarları (egzersiz bazlı hedefler)
        self.sets: Dict[str, int] = {k: v.default_sets   for k, v in EXERCISES.items()}
        self.reps: Dict[str, int] = {k: v.default_reps   for k, v in EXERCISES.items()}
        self.rest: Dict[str, int] = {k: v.rest_seconds   for k, v in EXERCISES.items()}

        # Menü
        self.secili_idx = 0
        self.egzersiz_kodlari = list(EXERCISES.keys())

        # Session
        self.session: Optional[WorkoutSession] = None
        self.app_state: AppState = AppState.MENU

        # Egzersiz çalışma durumu
        self.filtre: Optional[EMAFilter] = None
        self.filtre_sag: Optional[EMAFilter] = None
        self.dedektor: Optional[FazDedektoru] = None
        self.dedektor_sag: Optional[FazDedektoru] = None
        self.rep_counter: Optional[RepCounter] = None
        self.analyzer = None
        self.rehber: Optional[FazRehberi] = None

        # Kontrol
        self.duraklatildi = False
        self.rest_duraklatildi = False
        self.ozet_kaydedildi_mesaj: Optional[str] = None

        # Araçlar
        self.recorder = SessionRecorder(self.settings.session_dir)
        self.son_oturumlar = self.recorder.son_oturumlari_oku(3)

        # Kamera + model
        model_hazirla()
        self.cap = cv2.VideoCapture(self.settings.kamera_indeks)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.settings.kamera_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.kamera_h)

        opts = mp_vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            min_pose_detection_confidence=self.settings.min_tespit_guveni,
            min_tracking_confidence=self.settings.min_takip_guveni,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
        self.frame_count = 0

        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

    # -------------------------------------------------------------------------
    # ANA DÖNGÜ
    # -------------------------------------------------------------------------
    def run(self):
        try:
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    print("Kamera okunamadi.")
                    break

                frame = cv2.flip(frame, 1)  # ayna görünümü

                if self.app_state == AppState.MENU:
                    devam = self._menu_frame(frame)
                elif self.app_state == AppState.WORKOUT:
                    devam = self._workout_frame(frame)
                else:  # SUMMARY
                    devam = self._summary_frame(frame)

                if not devam:
                    break

                try:
                    if cv2.getWindowProperty(self.WINDOW_NAME,
                                             cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break
        finally:
            self.kapat()

    # -------------------------------------------------------------------------
    # MENU EKRANI
    # -------------------------------------------------------------------------
    def _menu_frame(self, frame) -> bool:
        canvas = frame.copy()
        ui.draw_menu(canvas, self.secili_idx,
                     self.sets, self.reps, self.rest,
                     self.son_oturumlar)
        cv2.imshow(self.WINDOW_NAME, canvas)

        key = cv2.waitKey(10) & 0xFF
        if key == 255:   # hiçbir tuş
            return True
        return self._menu_input(key)

    def _menu_input(self, key: int) -> bool:
        # Çıkış
        if key == ord('q'):
            return False

        # Seçim: 1/2/3
        if key in (ord('1'), ord('2'), ord('3')):
            self.secili_idx = key - ord('1')
            return True

        # Navigasyon (k=up, j=down, vim-style + ok tuşları)
        if key in (ord('k'), ord('w'), 82):       # yukarı
            self.secili_idx = (self.secili_idx - 1) % len(self.egzersiz_kodlari)
        elif key in (ord('j'), ord('s'), 84):     # aşağı
            self.secili_idx = (self.secili_idx + 1) % len(self.egzersiz_kodlari)

        # Başlat: Enter veya Space
        if key in (13, 10, 32):
            self._start_exercise(self.egzersiz_kodlari[self.secili_idx])
            return True

        # Ayarlar (seçili egzersiz için)
        kod = self.egzersiz_kodlari[self.secili_idx]
        cfg = EXERCISES[kod]

        if key in (ord('+'), ord('=')):
            self.sets[kod] = min(cfg.max_sets, self.sets[kod] + 1)
        elif key == ord('-'):
            self.sets[kod] = max(cfg.min_sets, self.sets[kod] - 1)
        elif key == ord(']'):
            self.reps[kod] = min(cfg.max_reps, self.reps[kod] + 1)
        elif key == ord('['):
            self.reps[kod] = max(cfg.min_reps, self.reps[kod] - 1)
        elif key == ord('.'):
            self.rest[kod] = min(cfg.max_rest, self.rest[kod] + 5)
        elif key == ord(','):
            self.rest[kod] = max(cfg.min_rest, self.rest[kod] - 5)

        return True

    # -------------------------------------------------------------------------
    # WORKOUT EKRANI
    # -------------------------------------------------------------------------
    def _start_exercise(self, kod: str):
        """Yeni egzersize geçiş — tüm durumu sıfırla."""
        cfg = EXERCISES[kod]
        self.session = WorkoutSession(
            cfg,
            hedef_set=self.sets[kod],
            hedef_tekrar=self.reps[kod],
            dinlenme_sn=self.rest[kod],
        )
        self.session.basla()

        # Tek-açı egzersizleri için tek filtre/dedektör
        self.filtre      = EMAFilter(self.settings.ema_alpha)
        self.dedektor    = FazDedektoru(cfg, self.settings.min_faz_karesi)
        self.rep_counter = RepCounter(cfg)

        # Lateral için sağ kol için ek state
        if cfg.code == "lateral":
            self.filtre_sag   = EMAFilter(self.settings.ema_alpha)
            self.dedektor_sag = FazDedektoru(cfg, self.settings.min_faz_karesi)
        else:
            self.filtre_sag = None
            self.dedektor_sag = None

        self.analyzer = analyzer_olustur(cfg)
        self.rehber = FazRehberi(
            cfg,
            min_kare=self.settings.rehber_min_kare,
            tempo_ipucu=self.settings.rehber_tempo_ipucu,
            hiz_esik=self.settings.rehber_hiz_esik,
        )
        self.duraklatildi = False
        self.rest_duraklatildi = False
        self.ozet_kaydedildi_mesaj = None
        self.app_state = AppState.WORKOUT

    def _workout_frame(self, frame) -> bool:
        # Önce tuş oku (pause/skip işlemleri için)
        key = cv2.waitKey(10) & 0xFF

        if key == ord('q'):
            return False
        if key == ord('m'):
            self._back_to_menu()
            return True

        # Duraklatma
        if key == ord('p'):
            self._toggle_pause()

        # Dinlenme atlama
        if key == 32 and self.session.durum == SessionDurumu.DINLENME:
            self.session.sonraki_sete_gec()
            self.rep_counter.sifirla()
            self.dedektor.sifirla()
            self.filtre.sifirla()
            self.rehber.sifirla()
            if self.dedektor_sag:
                self.dedektor_sag.sifirla()
                self.filtre_sag.sifirla()

        # -------- Durum bazlı render --------
        durum = self.session.durum

        if durum == SessionDurumu.DINLENME:
            # Dinlenmede pose tespiti yok, ama kamera görüntüsü altta görünsün
            canvas, h, cam_w = ui.canvas_olustur(frame, self.settings.sidebar_w)
            ui.draw_header(canvas[:, :cam_w], self.session)
            ui.draw_sidebar(canvas, cam_w, self.settings.sidebar_w, h,
                            self.session, self.rep_counter, None, None)
            # Dinlenme otomatik bitti mi?
            if self.session.rest_timer.bitti and not self.rest_duraklatildi:
                self.session.sonraki_sete_gec()
                self.rep_counter.sifirla()
                self.dedektor.sifirla()
                self.filtre.sifirla()
                self.rehber.sifirla()
                if self.dedektor_sag:
                    self.dedektor_sag.sifirla()
                    self.filtre_sag.sifirla()
            ui.draw_rest_overlay(canvas, cam_w, h, self.session)
            if self.duraklatildi:
                ui.draw_pause_overlay(canvas, cam_w, h)
            cv2.imshow(self.WINDOW_NAME, canvas)
            return True

        # AKTİF — pose tespiti yap
        if self.duraklatildi:
            canvas, h, cam_w = ui.canvas_olustur(frame, self.settings.sidebar_w)
            ui.draw_header(canvas[:, :cam_w], self.session)
            ui.draw_sidebar(canvas, cam_w, self.settings.sidebar_w, h,
                            self.session, self.rep_counter, None, None)
            ui.draw_pause_overlay(canvas, cam_w, h)
            cv2.imshow(self.WINDOW_NAME, canvas)
            return True

        self._process_workout_frame(frame)
        return True

    def _process_workout_frame(self, frame):
        self.frame_count += 1
        h_c, w_c = frame.shape[:2]

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=ImageFormat.SRGB, data=image_rgb)
        try:
            results = self.landmarker.detect_for_video(mp_image, self.frame_count)
        except Exception:
            results = None

        image = frame.copy()
        analiz: Optional[FormAnalizi] = None
        aci: Optional[float] = None
        aci_label = "ACI"
        extra: list = []
        rehber_metni = ""

        cfg = self.session.config

        if results and results.pose_landmarks:
            lm = results.pose_landmarks[0]

            if self.settings.show_skeleton:
                ui.draw_skeleton(image, lm, w_c, h_c)

            if not check_stance(lm, cfg.stance):
                ui.draw_stance_warning(image, cfg)
            else:
                aci, analiz, aci_label, extra, rehber_metni = \
                    self._egzersiz_guncelle(lm, w_c, h_c, image)

        # Canvas & sidebar (analiz header'a da gider → risk rozeti)
        canvas, h, cam_w = ui.canvas_olustur(image, self.settings.sidebar_w)
        ui.draw_header(canvas[:, :cam_w], self.session, analiz)
        ui.draw_sidebar(canvas, cam_w, self.settings.sidebar_w, h,
                        self.session, self.rep_counter, analiz, aci,
                        aci_label, extra_satirlar=extra)

        # Canlı faz rehberi — form "yanlis" iken gizlenir, risk mesajı baskın
        if (self.settings.show_rehber and rehber_metni
                and analiz is not None and analiz.durum != "yanlis"):
            ui.draw_faz_rehberi(canvas[:, :cam_w], rehber_metni)

        # Rep tamamlanma animasyonu (kısa süre)
        if self.rep_counter.son_metrik_taze:
            ui.draw_rep_pulse(canvas[:, :cam_w], self.rep_counter.count,
                              self.rep_counter.son_metrik)

        # Set tamamlandı mı?
        if self.rep_counter.count >= self.session.hedef_tekrar:
            ort_skor = self.rep_counter.ortalama_skor
            self.session.set_onayla(
                rep_count=self.rep_counter.count,
                gecersiz_count=self.rep_counter.gecersiz_count,
                ort_skor=ort_skor,
                tekrarlar=list(self.rep_counter.gecmis),
            )
            if self.session.durum == SessionDurumu.TAMAMLAND:
                # Otomatik kaydet
                try:
                    self.recorder.kaydet(self.session)
                    self.son_oturumlar = self.recorder.son_oturumlari_oku(3)
                    self.ozet_kaydedildi_mesaj = "Antrenman kaydedildi"
                except Exception as e:
                    self.ozet_kaydedildi_mesaj = f"Kaydedilemedi: {e}"
                self.app_state = AppState.SUMMARY

        cv2.imshow(self.WINDOW_NAME, canvas)

    # -------------------------------------------------------------------------
    # Her egzersiz için landmark → açı → durum
    # -------------------------------------------------------------------------
    def _egzersiz_guncelle(self, lm, w_c: int, h_c: int, image):
        cfg = self.session.config

        if cfg.code in ("curl", "squat", "deadlift"):
            taraf = get_active_side(lm)
            idx = side_idx(taraf)

            if cfg.code == "curl":
                ham = calculate_angle(
                    get_xyz(lm, idx["omuz"]),
                    get_xyz(lm, idx["dirsek"]),
                    get_xyz(lm, idx["bilek"]),
                )
                aci_label = "KOL ACISI"
                vurgu_idx = idx["dirsek"]
            elif cfg.code == "deadlift":
                ham = calculate_angle(
                    get_xyz(lm, idx["omuz"]),
                    get_xyz(lm, idx["kalca"]),
                    get_xyz(lm, idx["diz"]),
                )
                aci_label = "KALCA ACISI"
                vurgu_idx = idx["kalca"]
            else:  # squat
                ham = calculate_angle(
                    get_xyz(lm, idx["kalca"]),
                    get_xyz(lm, idx["diz"]),
                    get_xyz(lm, idx["ayak"]),
                )
                aci_label = "DIZ ACISI"
                vurgu_idx = idx["diz"]

            aci = self.filtre.guncelle(ham)
            faz = self.dedektor.guncelle(aci)
            self.rep_counter.guncelle(faz, aci, self.dedektor)
            analiz = self.analyzer.analiz(aci, lm, taraf)
            rehber_metni = self.rehber.guncelle(faz, aci)

            # Eklem üzerinde açı rozeti
            if self.settings.show_angle_badges:
                px = int(lm[vurgu_idx].x * w_c)
                py = int(lm[vurgu_idx].y * h_c) - 6
                ui.draw_angle_badge(image, px, py, aci, analiz.durum)

            return aci, analiz, aci_label, [], rehber_metni

        # ---------- LATERAL (iki kol eş-zamanlı) ----------
        ham_sol = calculate_angle(
            get_xyz(lm, L.LEFT_HIP.value),
            get_xyz(lm, L.LEFT_SHOULDER.value),
            get_xyz(lm, L.LEFT_ELBOW.value),
        )
        ham_sag = calculate_angle(
            get_xyz(lm, L.RIGHT_HIP.value),
            get_xyz(lm, L.RIGHT_SHOULDER.value),
            get_xyz(lm, L.RIGHT_ELBOW.value),
        )
        aci_sol = self.filtre.guncelle(ham_sol)
        aci_sag = self.filtre_sag.guncelle(ham_sag)

        faz_sol = self.dedektor.guncelle(aci_sol)
        faz_sag = self.dedektor_sag.guncelle(aci_sag)

        # Ortalama açıyı faz/rep için kullan (iki kol aynı anda)
        # Her iki kol aynı fazdaysa rep sayılsın — tek bir ortak dedektör-benzeri mantık:
        # En zayıf kolu (küçük ROM yapan) baz al
        min_aci = min(aci_sol, aci_sag)

        # İki kol da aynı fazda mı? hem yukari hem asagi
        if faz_sol == faz_sag:
            # Her iki kolun dedektörleri senkron → sol dedektör üzerinden rep say
            self.rep_counter.guncelle(faz_sol, min_aci, self.dedektor)

        # Rehber: zayıf kolun açısı + sol faz (rep sayımıyla aynı referans)
        rehber_metni = self.rehber.guncelle(faz_sol, min_aci)

        # Analiz: her kol için + simetri
        lat: LateralAnalyzer = self.analyzer  # type: ignore
        an_sol = lat.analiz(aci_sol, lm, "sol")
        an_sag = lat.analiz(aci_sag, lm, "sag")
        simetri = lat.simetri_analiz(aci_sol, aci_sag, lm)

        # En kötü durumu ana mesaj yap
        durum_onceligi = {"yanlis": 0, "uyari": 1, "dogru": 2}
        ana = min([an_sol, an_sag, simetri],
                  key=lambda a: durum_onceligi[a.durum])

        if self.settings.show_angle_badges:
            for idx, aci_v, an in [
                (L.LEFT_ELBOW.value,  aci_sol, an_sol),
                (L.RIGHT_ELBOW.value, aci_sag, an_sag),
            ]:
                px = int(lm[idx].x * w_c)
                py = int(lm[idx].y * h_c) - 6
                ui.draw_angle_badge(image, px, py, aci_v, an.durum)

        extra = [
            ("Sol kol",  f"{int(aci_sol)} derece", an_sol.durum),
            ("Sag kol",  f"{int(aci_sag)} derece", an_sag.durum),
            ("Simetri",  simetri.mesaj,            simetri.durum),
        ]

        return min_aci, ana, "KOL (MIN)", extra, rehber_metni

    # -------------------------------------------------------------------------
    # ÖZET EKRANI
    # -------------------------------------------------------------------------
    def _summary_frame(self, frame) -> bool:
        canvas, h, cam_w = ui.canvas_olustur(frame, self.settings.sidebar_w)
        # Sidebar: session bilgisi
        ui.draw_sidebar(canvas, cam_w, self.settings.sidebar_w, h,
                        self.session, self.rep_counter, None, None)
        ui.draw_session_summary(canvas, cam_w, h, self.session,
                                self.ozet_kaydedildi_mesaj)
        cv2.imshow(self.WINDOW_NAME, canvas)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            return False
        if key == ord('m'):
            self._back_to_menu()
        elif key == ord('s'):
            try:
                dosya = self.recorder.kaydet(self.session)
                self.son_oturumlar = self.recorder.son_oturumlari_oku(3)
                self.ozet_kaydedildi_mesaj = f"Kaydedildi: {os.path.basename(dosya)}"
            except Exception as e:
                self.ozet_kaydedildi_mesaj = f"HATA: {e}"
        return True

    # -------------------------------------------------------------------------
    # Yardımcılar
    # -------------------------------------------------------------------------
    def _back_to_menu(self):
        self.session = None
        self.app_state = AppState.MENU

    def _toggle_pause(self):
        if self.session.durum == SessionDurumu.DINLENME:
            self.rest_duraklatildi = not self.rest_duraklatildi
            if self.rest_duraklatildi:
                self.session.rest_timer.duraklat()
            else:
                self.session.rest_timer.devam_et()
        else:
            self.duraklatildi = not self.duraklatildi

    def kapat(self):
        try:
            self.landmarker.close()
        except Exception:
            pass
        self.cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


# =============================================================================
def main():
    app = FitAIApp()
    app.run()


if __name__ == "__main__":
    main()
