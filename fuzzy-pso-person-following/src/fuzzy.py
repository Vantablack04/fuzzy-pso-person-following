# -*- coding: utf-8 -*-
"""
Contrôleur flou de poursuite de personne — consomme les sorties de V2_1.py.

Chaîne complète :
    V2_1.AngleDistanceEstimator  ->  distance (m) + angle (°) de la cible
    FuzzyPersonTracker           ->  vitesse (m/s) + rotation (°/s)
    RobotTracker                 ->  couche de sécurité autour du contrôleur
                                     (saturation, arrêt d'urgence, lissage)

Les deux entrées suivent exactement le contrat de V2_1 :
    entrée 1 : target["distance"]   distance lissée de la cible (m)
    entrée 2 : target["angle_deg"]  azimut signé (° ; négatif = GAUCHE,
                                    positif = DROITE de l'axe optique)

La base de règles couvre les 25 combinaisons (5 distances x 5 angles) : le
défuzzificateur a toujours au moins une règle active, quelle que soit l'entrée.

Usage :
    python fuzzy.py --test          # test hors ligne du contrôleur (sans caméra)
    python fuzzy.py                 # temps réel, fx depuis distance_calib.json
    python fuzzy.py --focal 985     # focale calibrée (chessboard_calibration.py)
    python fuzzy.py --hfov 70       # webcam grand angle sans calibration

Touches : q/ESC quitter | d overlay profondeur | r reset | s afficher la commande
"""

import argparse
import time
from collections import deque

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# NB : V2_1 (torch, transformers, ultralytics) n'est importé que par
# RobotTracker / run_tracker ; le contrôleur flou seul reste léger (--test).


# ---------------------------------------------------------------------------
# Contrôleur flou : (distance, angle) -> (vitesse, rotation)
# ---------------------------------------------------------------------------
class FuzzyPersonTracker:
    """Système de Mamdani : 2 entrées, 2 sorties, 25 règles, centroïde."""

    def __init__(self):
        # univers : bornes INCLUSES (10 m et 90° sont des entrées valides)
        self.distance = ctrl.Antecedent(np.arange(0, 10.001, 0.1), "distance")
        self.angle = ctrl.Antecedent(np.arange(-90, 91, 1), "angle")
        self.vitesse = ctrl.Consequent(np.arange(0, 2.001, 0.05), "vitesse")
        self.rotation = ctrl.Consequent(np.arange(-45, 46, 1), "rotation")

        self._define_membership_functions()
        self._define_rules()

        self.control_system = ctrl.ControlSystem(self.rules)
        self.controller = ctrl.ControlSystemSimulation(self.control_system)

    def _define_membership_functions(self):
        """Fonctions d'appartenance ; chaque univers est couvert sans trou."""
        # --- distance (m) ---
        self.distance["TRES_PROCHE"] = fuzz.trapmf(self.distance.universe, [0, 0, 0.5, 1.5])
        self.distance["PROCHE"] = fuzz.trimf(self.distance.universe, [0.5, 1.5, 3.0])
        self.distance["MOYEN"] = fuzz.trimf(self.distance.universe, [1.5, 3.5, 5.5])
        self.distance["LOIN"] = fuzz.trimf(self.distance.universe, [3.5, 5.5, 7.5])
        self.distance["TRES_LOIN"] = fuzz.trapmf(self.distance.universe, [5.5, 7.5, 10, 10])

        # --- angle (°) : convention V2_1, négatif = gauche ---
        # Partition forte (Ruspini) : somme des appartenances = 1 partout,
        # croisements à 0.5 -> pas de zone morte autour de 0.
        # Calée sur le capteur : avec une HFOV de 62-66° l'angle mesuré ne
        # dépasse jamais ~±33°, les EXTREMES doivent donc monter dès ±20°
        # (des extrêmes à ±40° comme avant ne se déclenchaient jamais).
        self.angle["GAUCHE_EXTREME"] = fuzz.trapmf(self.angle.universe, [-90, -90, -40, -20])
        self.angle["GAUCHE"] = fuzz.trimf(self.angle.universe, [-40, -20, 0])
        self.angle["CENTRE"] = fuzz.trimf(self.angle.universe, [-20, 0, 20])
        self.angle["DROITE"] = fuzz.trimf(self.angle.universe, [0, 20, 40])
        self.angle["DROITE_EXTREME"] = fuzz.trapmf(self.angle.universe, [20, 40, 90, 90])

        # --- vitesse linéaire (m/s) ---
        self.vitesse["ARRET"] = fuzz.trapmf(self.vitesse.universe, [0, 0, 0.1, 0.3])
        self.vitesse["TRES_LENT"] = fuzz.trimf(self.vitesse.universe, [0.1, 0.2, 0.4])
        self.vitesse["LENT"] = fuzz.trimf(self.vitesse.universe, [0.3, 0.5, 0.7])
        self.vitesse["MOYEN"] = fuzz.trimf(self.vitesse.universe, [0.6, 0.8, 1.0])
        self.vitesse["RAPIDE"] = fuzz.trimf(self.vitesse.universe, [0.9, 1.1, 1.3])
        self.vitesse["TRES_RAPIDE"] = fuzz.trapmf(self.vitesse.universe, [1.2, 1.4, 2.0, 2.0])

        # --- vitesse de rotation (°/s) ---
        # Même principe : partition symétrique à croisements 0.5 (sommets
        # 0, ±15, plateau ±30..45) -> surface de commande continue, sortie
        # proportionnelle à l'angle même pour les petites erreurs de cap.
        self.rotation["GAUCHE_RAPIDE"] = fuzz.trapmf(self.rotation.universe, [-45, -45, -30, -15])
        self.rotation["GAUCHE"] = fuzz.trimf(self.rotation.universe, [-30, -15, 0])
        self.rotation["CENTRE"] = fuzz.trimf(self.rotation.universe, [-15, 0, 15])
        self.rotation["DROITE"] = fuzz.trimf(self.rotation.universe, [0, 15, 30])
        self.rotation["DROITE_RAPIDE"] = fuzz.trapmf(self.rotation.universe, [15, 30, 45, 45])

    def _define_rules(self):
        """Table 5x5 complète : (distance, angle) -> (vitesse, rotation).

        Politique découplée, façon pure pursuit :
          - ROTATION : fonction de l'angle SEUL (colonne fixe : G_EXT ->
            G_RAPIDE, G -> G, C -> C, D -> D, D_EXT -> D_RAPIDE) ; l'urgence
            de recentrage ne dépend pas de la distance.
          - VITESSE : fonction de la distance, RÉDUITE aux angles extrêmes
            (cible près du bord du FOV -> on tourne d'abord, on avance après ;
            foncer avec 30° d'erreur de cap = perdre la cible du champ).
        """
        table = {
            ("TRES_PROCHE", "GAUCHE_EXTREME"): ("ARRET", "GAUCHE_RAPIDE"),
            ("TRES_PROCHE", "GAUCHE"):         ("ARRET", "GAUCHE"),
            ("TRES_PROCHE", "CENTRE"):         ("ARRET", "CENTRE"),
            ("TRES_PROCHE", "DROITE"):         ("ARRET", "DROITE"),
            ("TRES_PROCHE", "DROITE_EXTREME"): ("ARRET", "DROITE_RAPIDE"),

            ("PROCHE", "GAUCHE_EXTREME"): ("TRES_LENT", "GAUCHE_RAPIDE"),
            ("PROCHE", "GAUCHE"):         ("LENT", "GAUCHE"),
            ("PROCHE", "CENTRE"):         ("TRES_LENT", "CENTRE"),
            ("PROCHE", "DROITE"):         ("LENT", "DROITE"),
            ("PROCHE", "DROITE_EXTREME"): ("TRES_LENT", "DROITE_RAPIDE"),

            ("MOYEN", "GAUCHE_EXTREME"): ("LENT", "GAUCHE_RAPIDE"),
            ("MOYEN", "GAUCHE"):         ("MOYEN", "GAUCHE"),
            ("MOYEN", "CENTRE"):         ("MOYEN", "CENTRE"),
            ("MOYEN", "DROITE"):         ("MOYEN", "DROITE"),
            ("MOYEN", "DROITE_EXTREME"): ("LENT", "DROITE_RAPIDE"),

            ("LOIN", "GAUCHE_EXTREME"): ("MOYEN", "GAUCHE_RAPIDE"),
            ("LOIN", "GAUCHE"):         ("RAPIDE", "GAUCHE"),
            ("LOIN", "CENTRE"):         ("RAPIDE", "CENTRE"),
            ("LOIN", "DROITE"):         ("RAPIDE", "DROITE"),
            ("LOIN", "DROITE_EXTREME"): ("MOYEN", "DROITE_RAPIDE"),

            ("TRES_LOIN", "GAUCHE_EXTREME"): ("MOYEN", "GAUCHE_RAPIDE"),
            ("TRES_LOIN", "GAUCHE"):         ("RAPIDE", "GAUCHE"),
            ("TRES_LOIN", "CENTRE"):         ("TRES_RAPIDE", "CENTRE"),
            ("TRES_LOIN", "DROITE"):         ("RAPIDE", "DROITE"),
            ("TRES_LOIN", "DROITE_EXTREME"): ("MOYEN", "DROITE_RAPIDE"),
        }
        self.rules = [
            ctrl.Rule(self.distance[d] & self.angle[a],
                      (self.vitesse[v], self.rotation[r]))
            for (d, a), (v, r) in table.items()
        ]

    def compute(self, distance, angle):
        """Commande floue pour une mesure (distance en m, angle en °).

        Retourne (vitesse m/s, rotation °/s) ; (0, 0) en cas d'erreur (sécurité).
        """
        try:
            # clamp aux bornes réelles des univers (robuste aux flottants d'arange)
            distance = float(np.clip(distance, self.distance.universe[0],
                                     self.distance.universe[-1]))
            angle = float(np.clip(angle, self.angle.universe[0],
                                  self.angle.universe[-1]))

            self.controller.input["distance"] = distance
            self.controller.input["angle"] = angle
            self.controller.compute()

            return (float(self.controller.output["vitesse"]),
                    float(self.controller.output["rotation"]))
        except Exception as e:
            print(f"[fuzzy] erreur de calcul ({e}) -> commande nulle")
            return 0.0, 0.0

    def visualize(self):
        """Affiche les fonctions d'appartenance (matplotlib requis)."""
        import matplotlib.pyplot as plt
        for var in (self.distance, self.angle, self.vitesse, self.rotation):
            var.view()
        plt.show()


# ---------------------------------------------------------------------------
# Intégration V2_1 : estimation -> contrôle flou -> sécurité
# ---------------------------------------------------------------------------
class RobotTracker:
    """Pipeline complet : V2_1 fournit (distance, angle), le flou commande.

    Priorité de résolution de la focale identique à V2_1 :
    focal_px explicite > calib_file (distance_calib.json) > hfov_deg.

    controller : tout objet exposant compute(distance, angle) -> (v, w),
    ex. PSO.load_optimized("pso_best_params.json") ; défaut : le
    FuzzyPersonTracker de ce fichier.
    """

    def __init__(self, focal_px=None, calib_file="distance_calib.json",
                 hfov_deg=62.0, controller=None, **estimator_kwargs):
        # import paresseux : charge torch / YOLO / Depth Anything ici seulement
        from V2_1 import AngleDistanceEstimator, select_target

        self.estimator = AngleDistanceEstimator(
            focal_px=focal_px, calib_file=calib_file, hfov_deg=hfov_deg,
            **estimator_kwargs)
        self._select_target = select_target
        self.fuzzy_controller = (controller if controller is not None
                                 else FuzzyPersonTracker())

        # sécurité
        self.vitesse_max = 1.5        # m/s
        self.rotation_max = 45.0      # °/s
        self.distance_securite = 0.8  # m : arrêt d'urgence en dessous

        # lissage des commandes (moyenne mobile courte)
        self._hist_vitesse = deque(maxlen=3)
        self._hist_rotation = deque(maxlen=3)

        # état de la dernière frame, exposé pour le rendu
        self.people = []
        self.target = None

        print("RobotTracker prêt : "
              f"v_max {self.vitesse_max} m/s | rot_max {self.rotation_max} °/s | "
              f"d_securite {self.distance_securite} m")

    def process_frame(self, frame, debug=False):
        """Estime la scène puis calcule la commande de la frame.

        Retourne (vitesse, rotation), ou (None, None) si aucune cible valide.
        self.people / self.target sont mis à jour pour le rendu.
        """
        self.people = self.estimator.estimate(frame)
        self.target = self._select_target(self.people)

        if self.target is None:
            # pas de cible : purge du lissage pour ne pas rejouer
            # une commande périmée quand elle réapparaît
            self._hist_vitesse.clear()
            self._hist_rotation.clear()
            if debug:
                print("cible : aucune")
            return None, None

        distance = self.target["distance"]
        angle = self.target["angle_deg"]
        vitesse, rotation = self.fuzzy_controller.compute(distance, angle)

        # saturation
        vitesse = min(max(vitesse, 0.0), self.vitesse_max)
        rotation = min(max(rotation, -self.rotation_max), self.rotation_max)

        rotation = self._smooth(rotation, self._hist_rotation)

        # arrêt d'urgence APRÈS le lissage : le zéro ne doit pas être dilué
        # par la moyenne mobile (la rotation reste permise pour garder la cible)
        if distance < self.distance_securite:
            self._hist_vitesse.clear()
            vitesse = 0.0
            if debug:
                print(f"ARRET D'URGENCE : cible à {distance:.2f} m")
        else:
            vitesse = self._smooth(vitesse, self._hist_vitesse)

        if debug:
            print(f"cible ID {self.target['id']} : d={distance:.2f} m "
                  f"angle={angle:+.1f}° -> v={vitesse:.2f} m/s "
                  f"rot={rotation:+.1f} °/s")
        return vitesse, rotation

    @staticmethod
    def _smooth(value, history):
        history.append(value)
        return sum(history) / len(history)

    def reset(self):
        """Réinitialise tracks, buffers d'angle et lissage des commandes."""
        self.estimator.reset_tracks()
        self.estimator._angle_buf.clear()
        self._hist_vitesse.clear()
        self._hist_rotation.clear()
        self.people = []
        self.target = None
        print("Tracker réinitialisé")


# ---------------------------------------------------------------------------
# Boucle temps réel (réutilise la capture et le rendu de V2_1)
# ---------------------------------------------------------------------------
def run_tracker(source="0", focal_px=None, calib_file="distance_calib.json",
                hfov_deg=62.0, max_range=8.0, show_depth=True):
    import cv2
    from V2_1 import draw_label, open_capture, render

    tracker = RobotTracker(focal_px=focal_px, calib_file=calib_file,
                           hfov_deg=hfov_deg)
    cap = open_capture(source)
    print("Touches : q/ESC quitter | d overlay profondeur | r reset | "
          "s afficher la commande")

    fps_ema, t_prev = None, time.perf_counter()
    vitesse = rotation = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            vitesse, rotation = tracker.process_frame(frame)

            # FPS AVANT le rendu (render exige un fps numérique dès la 1re frame)
            t_now = time.perf_counter()
            inst = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst

            # rendu V2_1 (boxes, bandeau cible, radar) + bandeau commande
            frame = render(frame, tracker.people, fps_ema,
                           tracker.estimator.hfov_eff_deg,
                           tracker.estimator._depth_vis if show_depth else None,
                           max_range)
            if vitesse is not None:
                draw_label(frame, f"VITESSE  {vitesse:.2f} m/s",
                           (10, 94), bg=(0, 0, 150))
                draw_label(frame, f"ROTATION {rotation:+.1f} deg/s",
                           (10, 126), bg=(0, 0, 150))
            else:
                draw_label(frame, "COMMANDE : arret (aucune cible)",
                           (10, 94), bg=(60, 60, 60))

            cv2.imshow("Fuzzy tracker (V2.1 -> controleur flou)", frame)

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
                    print(f"commande : vitesse={vitesse:.2f} m/s "
                          f"rotation={rotation:+.1f} °/s")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    tracker.estimator.print_stats()


# ---------------------------------------------------------------------------
# Test hors ligne du contrôleur (aucune caméra, aucun modèle chargé)
# ---------------------------------------------------------------------------
def test_controller():
    print("Test hors ligne du contrôleur flou")
    controller = FuzzyPersonTracker()

    cases = [
        (3.5, 0),     # distance moyenne, centre
        (1.2, 15),    # proche, à droite
        (6.0, -20),   # loin, à gauche
        (0.5, 30),    # très proche, à droite
        (7.0, 0),     # loin, centre
        (1.0, -10),   # proche, légère gauche
        (8.5, 45),    # très loin, droite marquée
        (9.0, -75),   # très loin, extrême gauche
        (0.0, 0),     # borne basse distance
        (10.0, 90),   # bornes hautes distance et angle
        (12.0, -120), # hors bornes -> clamp
    ]

    print("-" * 58)
    print(f"{'distance':>10} {'angle':>8}   {'vitesse':>10} {'rotation':>12}")
    print("-" * 58)
    for distance, angle in cases:
        vitesse, rotation = controller.compute(distance, angle)
        print(f"{distance:>9.1f}m {angle:>+7.0f}°   {vitesse:>7.2f} m/s "
              f"{rotation:>+8.1f} °/s")
    print("-" * 58)
    print("Test terminé.")


def main():
    ap = argparse.ArgumentParser(
        description="Contrôleur flou de poursuite alimenté par V2_1.py "
                    "(distance + angle -> vitesse + rotation)")
    ap.add_argument("--test", action="store_true",
                    help="test hors ligne du contrôleur flou (sans caméra)")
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

    if args.test:
        test_controller()
        return

    run_tracker(source=args.source, focal_px=args.focal,
                calib_file=args.calib_file, hfov_deg=args.hfov,
                max_range=args.max_range)


if __name__ == "__main__":
    main()
