# -*- coding: utf-8 -*-
"""
fuzzy_pso.py — Poursuite temps réel (webcam) avec le contrôleur flou
OPTIMISÉ par PSO.

Chaîne complète :
    V2_1.AngleDistanceEstimator  ->  distance (m) + angle (°) de la cible
    contrôleur flou optimisé     ->  MFs de pso_best_params.json (PSO.py)
    RobotTracker (fuzzy.py)      ->  couche sécurité (saturation, lissage,
                                     arrêt d'urgence < 0.8 m)

Prérequis : lancer une fois  python PSO.py  pour produire pso_best_params.json.

Usage :
    python fuzzy_pso.py                  # webcam, fx depuis distance_calib.json
    python fuzzy_pso.py --focal 985      # focale calibrée (chessboard/pinhole)
    python fuzzy_pso.py --compare        # affiche AUSSI la commande de l'ancien
                                         # contrôleur (gris) pour voir l'écart
                                         # en direct sur les mêmes mesures
    python fuzzy_pso.py --source video.mp4

Touches : q/ESC quitter | d overlay profondeur | r reset | s afficher la commande
"""

import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(
        description="Poursuite temps réel avec le contrôleur flou optimisé "
                    "par PSO (webcam ou fichier vidéo)")
    ap.add_argument("--params", default="pso_best_params.json",
                    help="json produit par PSO.py (nœuds des MFs optimisées)")
    ap.add_argument("--compare", action="store_true",
                    help="affiche aussi la commande de l'ancien contrôleur "
                         "(brute, saturée) calculée sur les mêmes mesures")
    ap.add_argument("--source", default="0", help="index webcam ou chemin vidéo")
    ap.add_argument("--focal", type=float, default=None,
                    help="focale horizontale en px (prioritaire sur le reste)")
    ap.add_argument("--calib-file", default="distance_calib.json",
                    help="json de calibration pinhole dont lire focal_px")
    ap.add_argument("--hfov", type=float, default=62.0,
                    help="FOV horizontal en degrés si aucune focale connue")
    ap.add_argument("--max-range", type=float, default=8.0,
                    help="portée du radar vue-de-dessus (m)")
    args = ap.parse_args()

    if not Path(args.params).exists():
        raise SystemExit(f"{args.params} introuvable : lancez d'abord  "
                         "python PSO.py")

    # imports lourds APRÈS la validation des arguments
    import cv2
    from V2_1 import draw_label, open_capture, render
    from fuzzy import RobotTracker
    from PSO import FastController, baseline_mfs, load_optimized

    infos = json.loads(Path(args.params).read_text(encoding="utf-8"))
    print("Contrôleur optimisé PSO :")
    print(f"  optimisé le {infos['date']} | "
          f"coût {infos['cout']['avant']} -> {infos['cout']['apres']} "
          f"(gain {infos['cout']['gain_pct']:+.1f} %)")
    for k, v in infos["parametres"].items():
        print(f"  {k:<9}: " + ", ".join(f"{x:.2f}" for x in v))

    tracker = RobotTracker(focal_px=args.focal, calib_file=args.calib_file,
                           hfov_deg=args.hfov,
                           controller=load_optimized(args.params))

    # référence pour --compare : l'ancien contrôleur via le moteur rapide
    # (LUT), négligeable en temps de calcul face au réseau de profondeur
    reference = FastController(baseline_mfs()) if args.compare else None

    cap = open_capture(args.source)
    print("Touches : q/ESC quitter | d overlay profondeur | r reset | "
          "s afficher la commande")

    show_depth = True
    fps_ema, t_prev = None, time.perf_counter()
    vitesse = rotation = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            vitesse, rotation = tracker.process_frame(frame)

            t_now = time.perf_counter()
            inst = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst

            frame = render(frame, tracker.people, fps_ema,
                           tracker.estimator.hfov_eff_deg,
                           tracker.estimator._depth_vis if show_depth else None,
                           args.max_range)
            if vitesse is not None:
                draw_label(frame,
                           f"PSO  vitesse {vitesse:.2f} m/s  "
                           f"rotation {rotation:+.1f} deg/s",
                           (10, 94), bg=(150, 60, 0))
            else:
                draw_label(frame, "COMMANDE : arret (aucune cible)",
                           (10, 94), bg=(60, 60, 60))

            # commande de l'ancien contrôleur sur les MÊMES mesures
            # (brute + saturation ; la couche sécurité ne s'applique qu'à
            # la commande réellement suivie, celle du PSO)
            if reference is not None and tracker.target is not None:
                v0, r0 = reference.compute(tracker.target["distance"],
                                           tracker.target["angle_deg"])
                v0 = min(max(v0, 0.0), tracker.vitesse_max)
                r0 = min(max(r0, -tracker.rotation_max), tracker.rotation_max)
                draw_label(frame,
                           f"ANCIEN  vitesse {v0:.2f} m/s  "
                           f"rotation {r0:+.1f} deg/s",
                           (10, 126), bg=(60, 60, 60))

            cv2.imshow("Poursuite fuzzy optimisee PSO", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                show_depth = not show_depth
            if key == ord("r"):
                tracker.reset()
            if key == ord("s"):
                if vitesse is None:
                    print("commande : aucune (pas de cible)")
                else:
                    print(f"commande PSO : vitesse={vitesse:.2f} m/s "
                          f"rotation={rotation:+.1f} °/s")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    tracker.estimator.print_stats()


if __name__ == "__main__":
    main()
