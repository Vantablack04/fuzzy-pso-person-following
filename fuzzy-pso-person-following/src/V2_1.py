# -*- coding: utf-8 -*-
"""
V2.1 — distance (m) + ANGLE (°) de chaque personne par rapport à la caméra.

Extension de V2.py (Depth Anything V2 métrique + YOLOv8-pose) pensée comme
GÉNÉRATEUR D'ENTRÉES pour un contrôleur à logique floue :

    entrée 1 : distance de la cible          -> people[i]["distance"]   (m)
    entrée 2 : azimut signé de la cible      -> people[i]["angle_deg"]  (°)
               négatif = cible à GAUCHE de l'axe optique, positif = DROITE

Formule (modèle sténopé, cohérent avec le reste du projet) :
    angle = atan( (u_torse - cx) / fx )
    u_torse : abscisse moyenne des keypoints du torse — le MÊME point où la
              profondeur est échantillonnée, donc distance et angle décrivent
              exactement le même point physique.
    cx      : point principal (W/2 par défaut)
    fx      : focale horizontale en pixels, résolue par ordre de priorité :
              1) --focal N          (ex. fy du damier chessboard_calibration.py)
              2) distance_calib.json (focal_px de la calibration pinhole)
              3) --hfov D           (champ de vision horizontal, défaut 62°)

Affichage : angle dans les étiquettes, cible sélectionnée (personne valide la
plus proche) mise en évidence + bandeau CIBLE, et RADAR vue-de-dessus en bas
à droite (position (X, Z) = (d·sin θ, d·cos θ), cône du FOV, anneaux 2 m).

Usage :
    python V2_1.py                          # fx depuis distance_calib.json ou 62°
    python V2_1.py --focal 985 --save       # focale calibrée + log CSV
    python V2_1.py --hfov 70                # webcam grand angle sans calibration

Consommation dans votre boucle de contrôle flou :
    from V2_1 import AngleDistanceEstimator, select_target
    est = AngleDistanceEstimator(focal_px=985)
    people = est.estimate(frame)
    target = select_target(people)
    if target:
        fuzzy_controller.compute(target["distance"], target["angle_deg"])

Touches : q/ESC quitter | d overlay profondeur | r reset tracks
"""

import argparse
import csv
import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# réutilise le socle V2 : estimateur profondeur+pose, capture, briques de rendu
from V2 import DepthDistanceEstimator, distance_color, draw_label, open_capture

ANGLE_SMOOTH_WINDOW = 5     # médiane courte : l'angle doit rester réactif
                            # (c'est l'entrée la plus dynamique du contrôleur)


class AngleDistanceEstimator(DepthDistanceEstimator):
    """Ajoute l'azimut signé par personne aux sorties de V2."""

    def __init__(self, focal_px=None, calib_file="distance_calib.json",
                 hfov_deg=62.0, cx=None, **kwargs):
        super().__init__(**kwargs)
        self._focal_arg = focal_px
        self._calib_file = calib_file
        self._hfov_arg = hfov_deg
        self._cx_arg = cx

        self.fx = None              # résolus à la première frame (besoin de W)
        self.cx = None
        self.hfov_eff_deg = None    # FOV réel déduit de fx (pour le radar)
        self._angle_buf: dict[int, deque] = {}

    def _ensure_intrinsics(self, frame_w):
        """Résout fx/cx une seule fois : --focal > calib json > --hfov."""
        if self.fx is not None:
            return
        calib_path = Path(self._calib_file) if self._calib_file else None
        if self._focal_arg:
            self.fx = float(self._focal_arg)
            src = "--focal"
        elif calib_path and calib_path.exists():
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            self.fx = float(data["focal_px"])
            src = str(calib_path)
        else:
            self.fx = (frame_w / 2) / math.tan(math.radians(self._hfov_arg) / 2)
            src = f"--hfov {self._hfov_arg} deg (non calibre, approximatif)"
        self.cx = float(self._cx_arg) if self._cx_arg is not None else frame_w / 2
        self.hfov_eff_deg = math.degrees(2 * math.atan((frame_w / 2) / self.fx))
        print(f"[angle] fx = {self.fx:.1f} px (source : {src}) | "
              f"cx = {self.cx:.0f} | FOV horizontal = {self.hfov_eff_deg:.1f} deg")

    def estimate(self, frame):
        """Sorties V2 (distance lissée, bbox, conf, points) + angle_deg lissé
        et angle_raw par personne."""
        people = super().estimate(frame)
        self._ensure_intrinsics(frame.shape[1])

        for p in people:
            p["angle_deg"] = None
            p["angle_raw"] = None
            if p["points"]:
                u = float(np.mean([pt[0] for pt in p["points"]]))
                theta = math.degrees(math.atan((u - self.cx) / self.fx))
                buf = self._angle_buf.setdefault(
                    p["id"], deque(maxlen=ANGLE_SMOOTH_WINDOW))
                buf.append(theta)
                p["angle_raw"] = theta
                p["angle_deg"] = float(np.median(buf))

        # purge synchronisée avec le TTL des tracks V2
        if self.frame_idx % 30 == 0:
            for tid in list(self._angle_buf):
                if tid not in self.tracks:
                    del self._angle_buf[tid]
        return people


def select_target(people):
    """Cible du contrôleur : la personne VALIDE la plus proche.
    Retourne son dict complet, ou None."""
    valid = [p for p in people
             if p["distance"] is not None and p["angle_deg"] is not None]
    return min(valid, key=lambda p: p["distance"]) if valid else None


# ---------------------------------------------------------------------------
# Rendu V2.1 : étiquettes avec angle, bandeau cible, radar vue-de-dessus
# ---------------------------------------------------------------------------
def draw_radar(frame, people, target_id, hfov_deg, max_range=8.0, size=170):
    """Mini vue de dessus en bas à droite : caméra en bas-centre du panneau,
    cône du FOV, anneaux tous les 2 m, un point par personne en (X, Z)."""
    h, w = frame.shape[:2]
    m = 12
    x0, y0 = w - size - m, h - size - m
    if x0 < 0 or y0 < 0:
        return
    roi = frame[y0:y0 + size, x0:x0 + size]
    cv2.addWeighted(np.full_like(roi, 25), 0.75, roi, 0.25, 0, roi)

    cam = (size // 2, size - 10)
    scale = (size - 26) / max_range          # pixels par mètre
    font = cv2.FONT_HERSHEY_SIMPLEX

    for r in range(2, int(max_range) + 1, 2):
        cv2.circle(roi, cam, int(r * scale), (70, 70, 70), 1)
        cv2.putText(roi, f"{r}m", (cam[0] + 4, cam[1] - int(r * scale) + 12),
                    font, 0.35, (150, 150, 150), 1, cv2.LINE_AA)

    half = math.radians((hfov_deg or 62.0) / 2)
    L = max_range * scale
    for s in (-1, 1):                        # bords du champ de vision
        cv2.line(roi, cam, (int(cam[0] + s * L * math.sin(half)),
                            int(cam[1] - L * math.cos(half))), (90, 90, 90), 1)
    cv2.line(roi, cam, (cam[0], int(cam[1] - L)), (60, 60, 60), 1)  # axe optique

    for p in people:
        if p["distance"] is None or p["angle_deg"] is None:
            continue
        th = math.radians(p["angle_deg"])
        px = int(cam[0] + p["distance"] * math.sin(th) * scale)
        py = int(cam[1] - p["distance"] * math.cos(th) * scale)
        if 0 <= px < size and 0 <= py < size:
            cv2.circle(roi, (px, py), 5, distance_color(p["distance"]), -1)
            if p["id"] == target_id:
                cv2.circle(roi, (px, py), 9, (255, 255, 255), 2)

    cv2.putText(roi, "vue de dessus", (8, 14), font, 0.4,
                (200, 200, 200), 1, cv2.LINE_AA)


def render(frame, people, fps, hfov_deg, depth_vis=None, max_range=8.0):
    """Overlay profondeur d'abord, annotations ensuite (HUD lisible)."""
    if depth_vis is not None:
        frame = cv2.addWeighted(frame, 0.7, depth_vis, 0.3, 0)

    target = select_target(people)
    tid = target["id"] if target else None

    for p in people:
        x1, y1, x2, y2 = p["bbox"]
        d, a = p["distance"], p["angle_deg"]
        if d is None:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 200), 2)
            draw_label(frame, f"ID {p['id']} | mesure indisponible",
                       (x1, max(y1 - 8, 22)), bg=(60, 60, 60))
            continue

        color = distance_color(d)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color,
                      3 if p["id"] == tid else 2)
        for pt in p["points"]:
            cv2.circle(frame, tuple(map(int, pt)), 4, (255, 0, 0), -1)
        angle_txt = f"{a:+.1f} deg" if a is not None else "angle ?"
        draw_label(frame, f"ID {p['id']} | {d:.2f} m | {angle_txt}",
                   (x1, max(y1 - 8, 22)), fg=color)

    draw_label(frame, f"FPS {fps:.1f}", (10, 30))
    if target:  # les deux entrées du contrôleur flou, lisibles d'un coup d'oeil
        draw_label(frame,
                   f"CIBLE ID {tid}  d = {target['distance']:.2f} m  "
                   f"angle = {target['angle_deg']:+.1f} deg",
                   (10, 62), bg=(0, 90, 0))
    else:
        draw_label(frame, "CIBLE : aucune", (10, 62), bg=(60, 60, 60))

    draw_radar(frame, people, tid, hfov_deg, max_range)
    return frame


# ---------------------------------------------------------------------------
# Boucle principale (CSV enrichi de l'angle)
# ---------------------------------------------------------------------------
def run(estimator, source="0", show_depth=True, save_csv=False, max_range=8.0):
    cap = open_capture(source)
    csv_file, csv_writer = None, None
    if save_csv:
        path = Path(f"fuzzy_inputs_{datetime.now():%Y%m%d_%H%M%S}.csv")
        csv_file = open(path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["timestamp", "id", "distance_m", "distance_raw_m",
                             "angle_deg", "angle_raw_deg", "confidence",
                             "is_target"])
        print(f"Log CSV -> {path}")

    print("Touches : q/ESC quitter | d overlay profondeur | r reset tracks")
    fps_ema, t_prev = None, time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            people = estimator.estimate(frame)
            target = select_target(people)
            tid = target["id"] if target else None

            if csv_writer:
                now = time.time()
                for p in people:
                    if p["distance"] is not None:
                        csv_writer.writerow([
                            now, p["id"],
                            f"{p['distance']:.3f}", f"{p['distance_raw']:.3f}",
                            "" if p["angle_deg"] is None else f"{p['angle_deg']:.2f}",
                            "" if p["angle_raw"] is None else f"{p['angle_raw']:.2f}",
                            f"{p['confidence']:.3f}",
                            int(p["id"] == tid)])

            t_now = time.perf_counter()
            inst = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst

            frame = render(frame, people, fps_ema, estimator.hfov_eff_deg,
                           estimator._depth_vis if show_depth else None,
                           max_range)
            cv2.imshow("V2.1 - distance + angle (entrees fuzzy)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                show_depth = not show_depth
            if key == ord("r"):
                estimator.reset_tracks()
                estimator._angle_buf.clear()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()

    estimator.print_stats()


def main():
    ap = argparse.ArgumentParser(
        description="V2.1 : distance + angle par personne "
                    "(entrées d'un contrôleur à logique floue)")
    # options héritées de V2
    ap.add_argument("--source", default="0", help="index webcam ou chemin vidéo")
    ap.add_argument("--domain", choices=("indoor", "outdoor"), default="indoor")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="recalage d'échelle de la profondeur")
    ap.add_argument("--depth-every", type=int, default=2)
    ap.add_argument("--depth-width", type=int, default=518)
    ap.add_argument("--yolo-model", default="yolov8n-pose.pt")
    ap.add_argument("--no-depth-viz", action="store_true")
    ap.add_argument("--save", action="store_true",
                    help="log CSV distance+angle (fuzzy_inputs_*.csv)")
    # options propres à V2.1 (angle)
    ap.add_argument("--focal", type=float, default=None,
                    help="focale horizontale en px (prioritaire sur le reste)")
    ap.add_argument("--calib-file", default="distance_calib.json",
                    help="json de calibration pinhole dont lire focal_px")
    ap.add_argument("--hfov", type=float, default=62.0,
                    help="FOV horizontal en degres si aucune focale connue")
    ap.add_argument("--cx", type=float, default=None,
                    help="point principal en px (defaut : largeur/2)")
    ap.add_argument("--max-range", type=float, default=8.0,
                    help="portee du radar vue-de-dessus (m)")
    args = ap.parse_args()

    estimator = AngleDistanceEstimator(
        focal_px=args.focal, calib_file=args.calib_file,
        hfov_deg=args.hfov, cx=args.cx,
        domain=args.domain, scale=args.scale, depth_every=args.depth_every,
        depth_width=args.depth_width, yolo_model=args.yolo_model)
    run(estimator, source=args.source, show_depth=not args.no_depth_viz,
        save_csv=args.save, max_range=args.max_range)


if __name__ == "__main__":
    main()
