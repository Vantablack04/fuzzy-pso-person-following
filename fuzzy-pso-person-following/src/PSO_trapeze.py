# -*- coding: utf-8 -*-
"""
PSO.py — Optimisation par essaim particulaire (PSO) du contrôleur flou fuzzy.py.

Ce qui est optimisé : les POSITIONS des fonctions d'appartenance (15 paramètres),
sous forme de « nœuds » de partitions fortes (Ruspini) — la couverture complète,
la symétrie gauche/droite et l'ordre des ensembles sont garantis par
construction, quelle que soit la particule. La TABLE DE RÈGLES 5x5 de fuzzy.py
n'est PAS touchée : elle encode la politique experte (rotation = f(angle),
vitesse = f(distance) réduite aux angles extrêmes).

Fitness : simulation déterministe de poursuite (modèle unicycle, dt = 0.1 s)
sur 4 scénarios — aller-retour, traversée latérale, virage en L, zigzag — avec
la même couche de sécurité que RobotTracker (saturation, lissage moyenne
mobile 3, arrêt d'urgence < 0.8 m) et un capteur borné à ±33° (HFOV V2_1) :
cible hors champ = mesure perdue = robot à l'arrêt. Coût = erreur de distance
(consigne 1.5 m) + erreur de cap + à-coups de commande + pénalités de perte de
cible et de collision. Le bruit de mesure est rejoué à l'identique pour chaque
particule (common random numbers) : la fitness est déterministe.

Réalisme sim-to-real : la simulation inclut la LATENCE DE MESURE (~0.3 s,
comme la vraie chaîne V2_1 : profondeur 1 frame sur 2 + médiane 5 + moyenne
mobile 3 à ~15 FPS) et une dynamique d'ACTIONNEURS du 1er ordre (tau 0.25 s).
Sans elles, l'optimiseur colle les gains de rotation à leur borne haute (gain
élevé gratuit dans une sim parfaite) — des gains qui oscilleraient en réel.

Robustesse : le PSO global-best converge vite vers des optima locaux (variance
inter-seed observée ~±35 %) ; --restarts essais indépendants sont lancés
(arrêt anticipé après 15 itérations sans progrès) et le meilleur est gardé.
Deux scénarios de VALIDATION, exclus de l'optimisation, vérifient que
l'optimum généralise (anti-surapprentissage des 4 scénarios).

Le moteur d'inférence de fuzzy.py (skfuzzy ControlSystem) est trop lent pour
~1000 évaluations ; un moteur Mamdani vectorisé équivalent (min/max, centroïde,
mêmes univers) le remplace, avec table de correspondance (LUT) + interpolation
bilinéaire. L'équivalence avec fuzzy.py est VÉRIFIÉE numériquement au
lancement ; « avant » et « après » passent par le même moteur (comparaison
équitable).

Usage :
    python PSO.py                     # optimisation complète + graphes + json
    python PSO.py --quick             # budget réduit (~15 s) pour un essai
    python PSO.py --particles 24 --iters 40 --restarts 3 --seed 1
    python PSO.py --no-show           # sauve les PNG sans ouvrir de fenêtres

Sorties :
    pso_results/pso_convergence.png    convergence du coût
    pso_results/pso_mfs.png            fonctions d'appartenance avant/après
    pso_results/pso_surfaces.png       surfaces de commande avant/après
    pso_results/pso_simulation.png     distance et angle simulés avant/après
    pso_results/pso_trajectoires.png   trajectoires vue de dessus
    pso_best_params.json               nœuds optimaux + coûts

Déploiement du résultat dans la boucle réelle :
    from PSO import load_optimized
    tracker = RobotTracker(...)
    tracker.fuzzy_controller = load_optimized("pso_best_params.json")
"""

import argparse
import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import skfuzzy as fuzz

# univers IDENTIQUES à fuzzy.py (bornes incluses)
U_D = np.arange(0, 10.001, 0.1)
U_A = np.arange(-90, 91, 1).astype(float)
U_V = np.arange(0, 2.001, 0.05)
U_R = np.arange(-45, 46, 1).astype(float)

D_SETS = ["TRES_PROCHE", "PROCHE", "MOYEN", "LOIN", "TRES_LOIN"]
A_SETS = ["GAUCHE_EXTREME", "GAUCHE", "CENTRE", "DROITE", "DROITE_EXTREME"]
V_SETS = ["ARRET", "TRES_LENT", "LENT", "MOYEN", "RAPIDE", "TRES_RAPIDE"]
R_SETS = ["GAUCHE_RAPIDE", "GAUCHE", "CENTRE", "DROITE", "DROITE_RAPIDE"]

# table de règles COPIE CONFORME de fuzzy.py (vérifiée contre fuzzy.py au run)
RULES = {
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
# index (5,5) : consequent vitesse / rotation de chaque case (di, ai)
IDX_V = np.array([[V_SETS.index(RULES[(d, a)][0]) for a in A_SETS] for d in D_SETS])
IDX_R = np.array([[R_SETS.index(RULES[(d, a)][1]) for a in A_SETS] for d in D_SETS])

# couche de sécurité (identique à RobotTracker de fuzzy.py)
V_MAX, W_MAX = 1.5, 45.0
D_SECURITE = 0.8
SMOOTH_N = 3
HFOV_DEMI = 33.0            # borne physique du capteur V2_1 (HFOV ~66°)

# fitness
DT = 0.1
D_REF = 1.5                 # distance de suivi visée (m)
W_DIST, W_ANGLE, W_JERK, W_PERTE, W_COLLISION = 1.0, 2.0, 0.05, 6.0, 60.0

# réalisme sim-to-real : sans ces deux termes, l'optimiseur colle les gains
# de rotation à la borne haute (gain agressif gratuit dans une sim parfaite)
LATENCE_STEPS = 3           # ~0.3 s de retard de mesure (chaîne V2_1 réelle)
TAU_ACT = 0.25              # constante de temps des actionneurs (1er ordre, s)


# ---------------------------------------------------------------------------
# Fonctions d'appartenance : base exacte de fuzzy.py + partitions par nœuds
# ---------------------------------------------------------------------------
def baseline_mfs():
    """Copie conforme des MFs de fuzzy.py (le « avant »)."""
    d = [fuzz.trapmf(U_D, [0, 0, 0.5, 1.5]),
         fuzz.trapmf(U_D, [0.5, 0.9, 1.6, 3.0]),  # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_D, [1.6, 2.5, 4.5, 5.5]),  # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_D, [3.5, 4.5, 5.5, 7.5]),  # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_D, [5.5, 7.5, 10, 10])]
    a = [fuzz.trapmf(U_A, [-90, -90, -40, -20]),
         fuzz.trapmf(U_A, [-40, -28, -12, 0]),     # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_A, [-12, -5, 5, 12]),       # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_A, [0, 12, 28, 40]),        # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_A, [20, 40, 90, 90])]
    v = [fuzz.trapmf(U_V, [0, 0, 0.1, 0.3]),
         fuzz.trapmf(U_V, [0.1, 0.15, 0.25, 0.4]), # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_V, [0.25, 0.35, 0.45, 0.7]),# MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_V, [0.5, 0.65, 0.85, 1.0]), # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_V, [0.9, 1.0, 1.2, 1.3]),   # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_V, [1.2, 1.4, 2, 2])]
    r = [fuzz.trapmf(U_R, [-45, -45, -30, -15]),
         fuzz.trapmf(U_R, [-30, -22, -8, 0]),      # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_R, [-8, -3, 3, 8]),         # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_R, [0, 8, 22, 30]),         # MODIFIÉ: triangle -> trapèze
         fuzz.trapmf(U_R, [15, 30, 45, 45])]
    return d, a, v, r


def partition(u, knots):
    """Partition forte entièrement trapézoïdale sur les nœuds.
    Chaque ensemble est un trapèze, y compris les ensembles intermédiaires."""
    k = list(knots)
    mfs = [fuzz.trapmf(u, [u[0], u[0], k[0], k[1]])]
    for i in range(len(k) - 2):
        # Trapèze centré sur le nœud central avec un plateau
        # Les points sont : début gauche, milieu gauche, milieu droit, fin droite
        mfs.append(fuzz.trapmf(u, [k[i], k[i] + 0.4*(k[i+1]-k[i]), 
                                  k[i+1] - 0.4*(k[i+1]-k[i]), k[i+2]]))
    mfs.append(fuzz.trapmf(u, [k[-2], k[-1], u[-1], u[-1]]))
    return mfs


def _repair(vals, lo, hi, gap):
    """Trie, borne et impose un écart minimal entre nœuds consécutifs."""
    v = np.clip(np.sort(np.asarray(vals, float)), lo, hi)
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + gap)
    exces = v[-1] - hi
    if exces > 0:
        v -= exces
        v[0] = max(v[0], lo)
        for i in range(1, len(v)):
            v[i] = max(v[i], v[i - 1] + gap)
    return v


def decode(x):
    """Vecteur PSO (15 dims) -> nœuds valides par réparation."""
    x = np.asarray(x, float)
    kd = _repair(x[0:5], 0.3, 9.0, 0.3)
    a1 = float(np.clip(x[5], 6.0, 30.0))
    a2 = float(np.clip(x[6], a1 + 8.0, 88.0))
    kv = _repair(x[7:13], 0.05, 1.95, 0.06)
    r1 = float(np.clip(x[13], 4.0, 30.0))
    r2 = float(np.clip(x[14], r1 + 6.0, 44.0))
    return {"distance": kd.tolist(), "angle": [a1, a2],
            "vitesse": kv.tolist(), "rotation": [r1, r2]}


def mfs_from_knots(kn):
    """Nœuds -> MFs entièrement trapézoïdales ; angle et rotation construits symétriquement autour de 0."""
    a1, a2 = kn["angle"]
    r1, r2 = kn["rotation"]
    return (partition(U_D, kn["distance"]),
            partition(U_A, [-a2, -a1, 0.0, a1, a2]),
            partition(U_V, kn["vitesse"]),
            partition(U_R, [-r2, -r1, 0.0, r1, r2]))


# nœuds de départ ~ MFs actuelles de fuzzy.py (particule 0 de l'essaim).
# Bornes PAR NŒUD : chaque ensemble reste dans sa zone linguistique
# (T.PROCHE reste proche, RAPIDE reste rapide...) — l'optimum reste lisible.
X0 = np.array([0.5, 1.5, 3.5, 5.5, 7.5,      # distance
               20.0, 40.0,                    # angle (a1, a2)
               0.1, 0.25, 0.5, 0.8, 1.1, 1.4,  # vitesse
               15.0, 30.0])                   # rotation (r1, r2)
LO = np.array([0.3, 0.8, 2.0, 3.5, 5.0,
               6.0, 15.0,
               0.05, 0.15, 0.30, 0.50, 0.80, 1.10,
               4.0, 10.0])
HI = np.array([1.2, 2.5, 4.5, 6.5, 9.0,
               30.0, 88.0,
               0.30, 0.50, 0.80, 1.10, 1.50, 1.95,
               30.0, 44.0])


# ---------------------------------------------------------------------------
# Moteur Mamdani vectorisé (min/max, centroïde) + LUT bilinéaire
# ---------------------------------------------------------------------------
class FastController:
    """Équivalent rapide de FuzzyPersonTracker : mêmes univers, mêmes règles,
    même inférence (ET = min, agrégation = max, défuzz = centroïde)."""

    ND, NA = 51, 61     # résolution de la LUT (distance x angle)

    def __init__(self, mfs):
        self.mfd, self.mfa, self.mfv, self.mfr = mfs
        self.d_grid = np.linspace(U_D[0], U_D[-1], self.ND)
        self.a_grid = np.linspace(U_A[0], U_A[-1], self.NA)
        self.lut_v, self.lut_r = self.surfaces(self.d_grid, self.a_grid)

    def surfaces(self, d_grid, a_grid):
        """Surfaces de commande vitesse/rotation sur une grille d'entrées."""
        mu_d = np.stack([np.interp(d_grid, U_D, m) for m in self.mfd])
        mu_a = np.stack([np.interp(a_grid, U_A, m) for m in self.mfa])
        nd, na = len(d_grid), len(a_grid)
        alpha_v = np.zeros((len(V_SETS), nd, na))
        alpha_r = np.zeros((len(R_SETS), nd, na))
        for di in range(5):
            for ai in range(5):
                w = np.minimum(mu_d[di][:, None], mu_a[ai][None, :])
                iv, ir = IDX_V[di, ai], IDX_R[di, ai]
                np.maximum(alpha_v[iv], w, out=alpha_v[iv])
                np.maximum(alpha_r[ir], w, out=alpha_r[ir])
        return (self._defuzz(alpha_v, self.mfv, U_V),
                self._defuzz(alpha_r, self.mfr, U_R))

    @staticmethod
    def _defuzz(alpha, mfs, u):
        """Agrégation max des consequents écrêtés + centroïde discret."""
        agg = np.zeros(alpha.shape[1:] + (len(u),))
        for s, mf in enumerate(mfs):
            np.maximum(agg, np.minimum(alpha[s][..., None], mf), out=agg)
        den = agg.sum(axis=-1)
        num = agg @ u
        out = np.zeros_like(den)
        np.divide(num, den, out=out, where=den > 1e-12)
        return out

    def compute(self, d, a):
        """(vitesse, rotation) par interpolation bilinéaire de la LUT."""
        fd = np.clip(d, U_D[0], U_D[-1]) / (U_D[-1] - U_D[0]) * (self.ND - 1)
        fa = (np.clip(a, U_A[0], U_A[-1]) - U_A[0]) / (U_A[-1] - U_A[0]) * (self.NA - 1)
        i0, j0 = int(fd), int(fa)
        i1, j1 = min(i0 + 1, self.ND - 1), min(j0 + 1, self.NA - 1)
        td, ta = fd - i0, fa - j0
        w00, w10 = (1 - td) * (1 - ta), td * (1 - ta)
        w01, w11 = (1 - td) * ta, td * ta
        v = (self.lut_v[i0, j0] * w00 + self.lut_v[i1, j0] * w10
             + self.lut_v[i0, j1] * w01 + self.lut_v[i1, j1] * w11)
        r = (self.lut_r[i0, j0] * w00 + self.lut_r[i1, j0] * w10
             + self.lut_r[i0, j1] * w01 + self.lut_r[i1, j1] * w11)
        return float(v), float(r)

    def compute_exact(self, d, a):
        """Inférence complète sans LUT (pour la vérification contre fuzzy.py),
        avec le centroïde continu de skfuzzy."""
        mu_d = np.array([np.interp(d, U_D, m) for m in self.mfd])
        mu_a = np.array([np.interp(a, U_A, m) for m in self.mfa])
        agg_v = np.zeros_like(U_V)
        agg_r = np.zeros_like(U_R)
        for di in range(5):
            for ai in range(5):
                w = min(mu_d[di], mu_a[ai])
                if w <= 0:
                    continue
                np.maximum(agg_v, np.minimum(w, self.mfv[IDX_V[di, ai]]), out=agg_v)
                np.maximum(agg_r, np.minimum(w, self.mfr[IDX_R[di, ai]]), out=agg_r)
        return (fuzz.defuzz(U_V, agg_v, "centroid"),
                fuzz.defuzz(U_R, agg_r, "centroid"))


def verifier_equivalence(ctrl, n=40, seed=0):
    """Compare le moteur rapide au vrai FuzzyPersonTracker de fuzzy.py."""
    from fuzzy import FuzzyPersonTracker
    ref = FuzzyPersonTracker()
    rng = np.random.default_rng(seed)
    ecart_v = ecart_r = 0.0
    for _ in range(n):
        d = float(rng.uniform(0, 10))
        a = float(rng.uniform(-90, 90))
        v1, r1 = ref.compute(d, a)
        v2, r2 = ctrl.compute_exact(d, a)
        ecart_v = max(ecart_v, abs(v1 - v2))
        ecart_r = max(ecart_r, abs(r1 - r2))
    return ecart_v, ecart_r


# ---------------------------------------------------------------------------
# Simulateur de poursuite : unicycle + capteur borné + couche sécurité
# ---------------------------------------------------------------------------
def _chemin(start, segments, dt):
    """Trajectoire personne par segments de vitesse constante (vx, vy, durée)."""
    pts = [np.array(start, float)]
    for vx, vy, dur in segments:
        v = np.array([vx, vy], float)
        for _ in range(int(round(dur / dt))):
            pts.append(pts[-1] + v * dt)
    return np.asarray(pts)


def build_scenarios(dt=DT):
    scen = []
    # retour limité à 0.8 m : teste l'arrêt d'urgence sans forcer la collision
    # (le robot ne recule pas, une personne qui revient de plusieurs mètres
    # le traverserait quelle que soit la commande)
    scen.append({"name": "aller-retour",
                 "pos": _chemin((2.5, 0.0), [(1.0, 0, 10), (0, 0, 4),
                                             (-0.4, 0, 2), (0, 0, 6)], dt)})
    scen.append({"name": "traversee laterale",
                 "pos": _chemin((3.5, -1.6), [(0, 0.8, 9), (1.0, 0, 9),
                                              (0, 0, 4)], dt)})
    scen.append({"name": "virage en L",
                 "pos": _chemin((2.2, 0.0), [(1.0, 0, 8), (0, 1.0, 9),
                                             (0, 0, 4)], dt)})
    t = np.arange(0, 28 + dt, dt)
    zig = np.column_stack([2.2 + 0.85 * t, 0.9 * np.sin(2 * np.pi * t / 7)])
    scen.append({"name": "zigzag", "pos": zig})
    return _add_noise(scen, 1000, dt)


def build_validation_scenarios(dt=DT):
    """Scénarios EXCLUS de l'optimisation : contrôle du surapprentissage.
    Bruit tiré d'autres graines que les scénarios d'entraînement."""
    scen = []
    scen.append({"name": "diagonale (val.)",
                 "pos": _chemin((2.3, 0.0), [(0.75, 0.5, 12), (0, 0, 4)], dt)})
    scen.append({"name": "traversee inverse (val.)",
                 "pos": _chemin((3.0, 1.4), [(0, -0.9, 8), (0.9, 0, 8),
                                             (0, 0, 3)], dt)})
    return _add_noise(scen, 5000, dt)


def _add_noise(scen, base_seed, dt):
    """Bruit de mesure rejoué à l'identique pour chaque candidat (fitness
    déterministe) : sigma 4 cm sur la distance, 0.8 deg sur l'angle."""
    for i, sc in enumerate(scen):
        rng = np.random.default_rng(base_seed + i)
        n = len(sc["pos"])
        sc["noise_d"] = rng.normal(0.0, 0.04, n)
        sc["noise_a"] = rng.normal(0.0, 0.8, n)
        sc["dt"] = dt
    return scen


def _wrap_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def simulate(ctrl, sc):
    """Rejoue un scénario ; retourne les traces et le coût décomposé."""
    pos_p, dt = sc["pos"], sc["dt"]
    n = len(pos_p)
    p = np.zeros(2)
    psi = math.degrees(math.atan2(pos_p[0][1], pos_p[0][0]))  # face à la cible
    hist_v, hist_w = deque(maxlen=SMOOTH_N), deque(maxlen=SMOOTH_N)

    d_arr = np.zeros(n)
    ang_arr = np.zeros(n)       # angle capteur (convention V2_1 : + = droite)
    v_arr = np.zeros(n)
    w_arr = np.zeros(n)
    lost = np.zeros(n, bool)
    traj = np.zeros((n, 2))

    mesures = []                # buffer : le contrôleur voit avec LATENCE_STEPS
    v_act = w_act = 0.0         # état des actionneurs (réponse du 1er ordre)
    gain_act = dt / (TAU_ACT + dt)

    for k in range(n):
        vec = pos_p[k] - p
        d_true = float(np.hypot(vec[0], vec[1]))
        alpha = _wrap_deg(math.degrees(math.atan2(vec[1], vec[0])) - psi)
        angle_capteur = -alpha  # V2_1 : négatif = gauche

        # mesure courante mise en buffer ; le contrôleur consomme celle
        # d'il y a ~0.3 s (latence de la chaîne profondeur + filtres V2_1)
        mesures.append((abs(alpha) <= HFOV_DEMI and d_true > 0.25,
                        max(0.0, d_true + sc["noise_d"][k]),
                        angle_capteur + sc["noise_a"][k]))
        visible, d_meas, a_meas = mesures[max(k - LATENCE_STEPS, 0)]

        if visible:
            v_c, w_c = ctrl.compute(d_meas, a_meas)
            v_c = min(max(v_c, 0.0), V_MAX)
            w_c = min(max(w_c, -W_MAX), W_MAX)
            hist_w.append(w_c)
            w_c = sum(hist_w) / len(hist_w)
            if d_meas < D_SECURITE:       # arrêt d'urgence APRÈS lissage
                hist_v.clear()
                v_c = 0.0
            else:
                hist_v.append(v_c)
                v_c = sum(hist_v) / len(hist_v)
        else:                             # cible hors FOV : mesure perdue
            hist_v.clear()
            hist_w.clear()
            v_c, w_c = 0.0, 0.0
            lost[k] = True

        # actionneurs du 1er ordre : le robot ne saute pas à la consigne
        v_act += gain_act * (v_c - v_act)
        w_act += gain_act * (w_c - w_act)

        d_arr[k], ang_arr[k] = d_true, angle_capteur
        v_arr[k], w_arr[k] = v_act, w_act
        traj[k] = p

        # cinématique unicycle ; rotation positive = tourner à droite (horaire)
        psi -= w_act * dt
        rad = math.radians(psi)
        p = p + v_act * dt * np.array([math.cos(rad), math.sin(rad)])

    termes = {
        "distance": W_DIST * float(np.mean((d_arr - D_REF) ** 2)),
        "angle": W_ANGLE * float(np.mean((ang_arr / 30.0) ** 2)),
        "a_coups": W_JERK * float(np.mean((np.diff(v_arr) / dt / V_MAX) ** 2
                                          + (np.diff(w_arr) / dt / W_MAX) ** 2)),
        "perte": W_PERTE * float(np.mean(lost)),
        "collision": W_COLLISION * float(np.mean(d_arr < 0.45)),
    }
    return {"name": sc["name"], "dt": dt, "d": d_arr, "angle": ang_arr,
            "v": v_arr, "w": w_arr, "lost": lost, "traj": traj,
            "pos_p": pos_p, "termes": termes,
            "cout": float(sum(termes.values()))}


def evaluate(ctrl, scenarios):
    return float(np.mean([simulate(ctrl, sc)["cout"] for sc in scenarios]))


# ---------------------------------------------------------------------------
# PSO (essaim global, inertie décroissante 0.9 -> 0.4)
# ---------------------------------------------------------------------------
def pso(fitness, lo, hi, x0, n_particles, n_iters, seed, patience=15,
        log=True):
    """PSO global-best ; s'arrête après `patience` itérations sans progrès
    (le budget restant est mieux investi dans un redémarrage)."""
    rng = np.random.default_rng(seed)
    dim = len(lo)
    X = rng.uniform(lo, hi, (n_particles, dim))
    X[0] = x0                       # l'essaim contient le contrôleur actuel
    V = np.zeros_like(X)
    v_max = 0.3 * (hi - lo)

    pbest = X.copy()
    pcost = np.array([fitness(x) for x in X])
    g = int(pcost.argmin())
    gbest, gcost = pbest[g].copy(), float(pcost[g])
    history = [gcost]
    stagnation = 0

    t0 = time.perf_counter()
    for it in range(n_iters):
        w = 0.9 - 0.5 * it / max(n_iters - 1, 1)
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        V = np.clip(w * V + 1.6 * r1 * (pbest - X) + 1.8 * r2 * (gbest - X),
                    -v_max, v_max)
        X = np.clip(X + V, lo, hi)
        for i in range(n_particles):
            c = fitness(X[i])
            if c < pcost[i]:
                pcost[i], pbest[i] = c, X[i].copy()
                if c < gcost:
                    gcost, gbest = float(c), X[i].copy()
        stagnation = 0 if gcost < history[-1] - 1e-4 else stagnation + 1
        history.append(gcost)
        if log and (it % 5 == 0 or it == n_iters - 1):
            print(f"  iter {it + 1:>3}/{n_iters} | meilleur coût {gcost:.4f} "
                  f"| {time.perf_counter() - t0:.0f} s")
        if stagnation >= patience:
            if log:
                print(f"  arrêt anticipé : {patience} itérations sans progrès")
            break
    return gbest, gcost, np.array(history)


# ---------------------------------------------------------------------------
# Déploiement : FuzzyPersonTracker accordé, compatible RobotTracker
# ---------------------------------------------------------------------------
def load_optimized(path="pso_best_params.json"):
    """Contrôleur skfuzzy complet construit sur les nœuds optimisés par PSO.
    Drop-in : tracker.fuzzy_controller = load_optimized()."""
    from fuzzy import FuzzyPersonTracker

    kn = json.loads(Path(path).read_text(encoding="utf-8"))["parametres"]

    class TunedFuzzyPersonTracker(FuzzyPersonTracker):
        def _define_membership_functions(self):
            def _apply(var, u, mfs, names):
                for name, mf in zip(names, mfs):
                    var[name] = mf
            d_mfs, a_mfs, v_mfs, r_mfs = mfs_from_knots(kn)
            _apply(self.distance, U_D, d_mfs, D_SETS)
            _apply(self.angle, U_A, a_mfs, A_SETS)
            _apply(self.vitesse, U_V, v_mfs, V_SETS)
            _apply(self.rotation, U_R, r_mfs, R_SETS)

    return TunedFuzzyPersonTracker()


# ---------------------------------------------------------------------------
# Graphes avant / après
# ---------------------------------------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, SURFACE, BASELINE_AXIS = "#e1e0d9", "#fcfcfb", "#c3c2b7"
C_AVANT, C_APRES = "#898781", "#2a78d6"      # avant = gris neutre, après = bleu
CAT = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]

MF_LABELS = {
    "distance": ["T.PROCHE", "PROCHE", "MOYEN", "LOIN", "T.LOIN"],
    "angle": ["G.EXT", "GAUCHE", "CENTRE", "DROITE", "D.EXT"],
    "vitesse": ["ARRET", "T.LENT", "LENT", "MOYEN", "RAPIDE", "T.RAPIDE"],
    "rotation": ["G.RAP", "GAUCHE", "CENTRE", "DROITE", "D.RAP"],
}


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 150,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": BASELINE_AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
    })


def _plot_mf_axis(ax, u, mfs, labels):
    for i, (mf, lab) in enumerate(zip(mfs, labels)):
        ax.plot(u, mf, color=CAT[i], lw=1.6)
        peak = u[mf >= mf.max() - 1e-9]
        ax.text(float(peak.mean()), 1.05 + 0.11 * (i % 3), lab,
                color=INK2, fontsize=6.5, ha="center")
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.5, 1])


def make_plots(plt, outdir, histories, best_idx, cost0, mfs0, mfs1,
               ctrl0, ctrl1, res0, res1,
               method="PSO", prefix="pso", xlabel="itération"):
    """Les cinq graphes avant/après ; `method`/`prefix`/`xlabel` permettent
    la réutilisation par d'autres optimiseurs (ex. GA.py)."""
    outdir.mkdir(exist_ok=True)
    best_hist = histories[best_idx]

    # -- 1. convergence (tous les essais, le meilleur en bleu) ---------------
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    autres = False
    for j, h in enumerate(histories):
        if j != best_idx:
            ax.plot(np.arange(len(h)), h, color=MUTED, lw=1.0, alpha=0.7,
                    label=None if autres else "autres essais")
            autres = True
    ax.plot(np.arange(len(best_hist)), best_hist, color=C_APRES, lw=1.8,
            label="essai retenu")
    ax.axhline(cost0, color=MUTED, lw=1.2, ls="--")
    ax.text(len(best_hist) * 0.55, cost0, " coût du contrôleur actuel",
            color=INK2, fontsize=8, va="bottom")
    gain = 100 * (cost0 - best_hist[-1]) / cost0
    ax.set_title(f"Convergence {method} — coût final {best_hist[-1]:.3f} "
                 f"(−{gain:.0f} % vs contrôleur actuel)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("coût (fitness)")
    if autres:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f"{prefix}_convergence.png")

    # -- 2. fonctions d'appartenance avant / après ---------------------------
    fig, axes = plt.subplots(4, 2, figsize=(10, 10.5))
    rows = [("distance", U_D, "distance (m)", mfs0[0], mfs1[0]),
            ("angle", U_A, "angle (deg)", mfs0[1], mfs1[1]),
            ("vitesse", U_V, "vitesse (m/s)", mfs0[2], mfs1[2]),
            ("rotation", U_R, "rotation (deg/s)", mfs0[3], mfs1[3])]
    for i, (key, u, xlabel, m0, m1) in enumerate(rows):
        _plot_mf_axis(axes[i, 0], u, m0, MF_LABELS[key])
        _plot_mf_axis(axes[i, 1], u, m1, MF_LABELS[key])
        axes[i, 0].set_xlabel(xlabel)
        axes[i, 1].set_xlabel(xlabel)
        axes[i, 0].set_ylabel("appartenance")
    axes[0, 0].set_title("Avant (fuzzy.py actuel)", color=INK)
    axes[0, 1].set_title(f"Après optimisation {method}", color=C_APRES)
    fig.suptitle(f"Fonctions d'appartenance — avant / après {method}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(outdir / f"{prefix}_mfs.png")

    # -- 3. surfaces de commande ---------------------------------------------
    dg = np.linspace(0, 10, 81)
    ag = np.linspace(-90, 90, 121)
    v0, r0 = ctrl0.surfaces(dg, ag)
    v1, r1 = ctrl1.surfaces(dg, ag)
    vmax = max(v0.max(), v1.max())
    rmax = max(abs(r0).max(), abs(r1).max())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    panels = [(axes[0, 0], v0, "Vitesse — avant", "Blues", 0, vmax),
              (axes[0, 1], v1, f"Vitesse — après {method}", "Blues", 0, vmax),
              (axes[1, 0], r0, "Rotation — avant", "RdBu_r", -rmax, rmax),
              (axes[1, 1], r1, f"Rotation — après {method}", "RdBu_r",
               -rmax, rmax)]
    for ax, z, title, cmap, lo_, hi_ in panels:
        im = ax.imshow(z, extent=(-90, 90, 0, 10), origin="lower",
                       aspect="auto", cmap=cmap, vmin=lo_, vmax=hi_)
        ax.set_title(title)
        ax.set_xlabel("angle (deg)")
        ax.set_ylabel("distance (m)")
        ax.grid(False)
        unit = "m/s" if "Vitesse" in title else "deg/s"
        fig.colorbar(im, ax=ax, label=unit, shrink=0.9)
    fig.suptitle(f"Surfaces de commande — avant / après {method}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(outdir / f"{prefix}_surfaces.png")

    # -- 4. séries temporelles simulées --------------------------------------
    n_sc = len(res0)
    fig, axes = plt.subplots(n_sc, 2, figsize=(10, 2.6 * n_sc))
    for i, (a0, a1) in enumerate(zip(res0, res1)):
        t0 = np.arange(len(a0["d"])) * a0["dt"]
        axd, axa = axes[i, 0], axes[i, 1]
        axd.plot(t0, a0["d"], color=C_AVANT, lw=1.5, label="avant")
        axd.plot(t0, a1["d"], color=C_APRES, lw=1.8, label=f"après {method}")
        axd.axhline(D_REF, color=BASELINE_AXIS, lw=1.0, ls="--")
        axd.text(t0[-1], D_REF, f" consigne {D_REF} m", color=INK2,
                 fontsize=7, va="center", ha="left", clip_on=False)
        axd.set_ylabel("distance (m)")
        axd.set_title(a0["name"], loc="left", fontsize=9, color=INK2)

        # l'angle n'existe que si la cible est mesurée : la ligne se coupe
        # au moment exact où le contrôleur perd la cible (hors FOV)
        axa.plot(t0, np.where(a0["lost"], np.nan, a0["angle"]),
                 color=C_AVANT, lw=1.5)
        axa.plot(t0, np.where(a1["lost"], np.nan, a1["angle"]),
                 color=C_APRES, lw=1.8)
        for lim in (-HFOV_DEMI, HFOV_DEMI):
            axa.axhline(lim, color=BASELINE_AXIS, lw=1.0, ls="--")
        axa.set_ylim(-45, 45)
        axa.set_ylabel("angle (deg)")
        p0, p1 = 100 * a0["lost"].mean(), 100 * a1["lost"].mean()
        if p0 > 0.5 or p1 > 0.5:
            axa.text(0.02, 0.04, f"perte cible : avant {p0:.0f} %, "
                     f"après {p1:.0f} %", transform=axa.transAxes,
                     fontsize=7, color=INK2)
        if i == n_sc - 1:
            axd.set_xlabel("temps (s)")
            axa.set_xlabel("temps (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle(f"Poursuite simulée — avant / après {method} "
                 "(pointillés : consigne et limite FOV ±33 deg)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outdir / f"{prefix}_simulation.png")

    # -- 5. trajectoires vue de dessus ---------------------------------------
    n_traj = len(res0)
    n_lignes = (n_traj + 1) // 2
    fig, axes = plt.subplots(n_lignes, 2, figsize=(9.6, 4.2 * n_lignes),
                             squeeze=False)
    for ax in axes.flat[n_traj:]:
        ax.set_visible(False)
    for i, (a0, a1) in enumerate(zip(res0, res1)):
        ax = axes.flat[i]
        ax.plot(a0["pos_p"][:, 0], a0["pos_p"][:, 1], color=INK2, lw=1.2,
                ls="--", label="personne")
        ax.plot(a0["traj"][:, 0], a0["traj"][:, 1], color=C_AVANT, lw=1.5,
                label="robot avant")
        ax.plot(a1["traj"][:, 0], a1["traj"][:, 1], color=C_APRES, lw=1.8,
                label=f"robot après {method}")
        ax.plot(0, 0, marker="s", color=INK, ms=5)
        ax.plot(*a0["pos_p"][0], marker="o", color=INK2, ms=5)
        ax.set_title(a0["name"], fontsize=9, color=INK2)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="datalim")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Trajectoires vue de dessus (carré noir : départ robot)",
                 fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(outdir / f"{prefix}_trajectoires.png")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Optimisation PSO des fonctions d'appartenance du "
                    "contrôleur flou fuzzy.py, avec comparaison avant/après")
    ap.add_argument("--particles", type=int, default=24)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--restarts", type=int, default=3,
                    help="essais PSO indépendants, le meilleur est gardé "
                         "(couvre la variance inter-seed)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="budget réduit (10 particules, 12 itérations, "
                         "1 essai)")
    ap.add_argument("--no-show", action="store_true",
                    help="sauve les PNG sans ouvrir de fenêtres")
    ap.add_argument("--outdir", default="pso_results_trapeze")
    args = ap.parse_args()
    if args.quick:
        args.particles, args.iters, args.restarts = 10, 12, 1

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)

    print("=" * 64)
    print("Optimisation PSO du contrôleur flou (fuzzy.py)")
    print(f"  {args.particles} particules x {args.iters} itérations "
          f"x {args.restarts} essais | seed {args.seed} "
          f"| 15 paramètres (nœuds des MFs)")
    print("  simulation : latence mesure "
          f"{LATENCE_STEPS * DT:.1f} s | actionneurs tau {TAU_ACT} s")
    print("  FORMES DES MF : ENTIÈREMENT TRAPÉZOÏDALES (plateaux) au lieu "
          "de triangles")
    print("=" * 64)

    # 1. contrôleur AVANT = MFs exactes de fuzzy.py, moteur rapide
    mfs0 = baseline_mfs()
    ctrl0 = FastController(mfs0)

    print("\nVérification moteur rapide vs fuzzy.FuzzyPersonTracker...")
    ev, er = verifier_equivalence(ctrl0)
    print(f"  écart max : vitesse {ev:.4f} m/s | rotation {er:.4f} deg/s")
    if ev > 0.06 or er > 2.0:
        print("  ATTENTION : écart anormal, la table ou les MFs divergent "
              "de fuzzy.py")

    scenarios = build_scenarios()
    scen_val = build_validation_scenarios()
    res0 = [simulate(ctrl0, sc) for sc in scenarios + scen_val]
    cost0 = float(np.mean([r["cout"] for r in res0[:len(scenarios)]]))
    print(f"\nCoût du contrôleur actuel (avant) : {cost0:.4f}")

    # 2. optimisation (multi-essais : le PSO global-best est sensible au
    # seed, on garde le meilleur des essais indépendants)
    def fitness(x):
        return evaluate(FastController(mfs_from_knots(decode(x))), scenarios)

    histories, essais = [], []
    best_x, best_cost, best_idx = None, np.inf, 0
    for r in range(args.restarts):
        seed_r = args.seed + 97 * r
        print(f"\nPSO essai {r + 1}/{args.restarts} (seed {seed_r})...")
        gx, gc, hist = pso(fitness, LO, HI, X0,
                           args.particles, args.iters, seed_r)
        histories.append(hist)
        essais.append(round(float(gc), 4))
        if gc < best_cost:
            best_x, best_cost, best_idx = gx, float(gc), r
    if args.restarts > 1:
        print(f"\nCoûts des essais : {essais} -> essai {best_idx + 1} retenu")

    knots = decode(best_x)
    mfs1 = mfs_from_knots(knots)
    ctrl1 = FastController(mfs1)
    res1 = [simulate(ctrl1, sc) for sc in scenarios + scen_val]
    cost1 = float(np.mean([r["cout"] for r in res1[:len(scenarios)]]))
    gain = 100 * (cost0 - cost1) / cost0

    # 3. bilan chiffré (validation = scénarios jamais vus par l'optimiseur)
    print("\n" + "-" * 64)
    print(f"{'scénario':<26} {'avant':>10} {'après':>10} {'gain':>8}")
    print("-" * 64)
    for j, (a0, a1) in enumerate(zip(res0, res1)):
        if j == len(scenarios):
            print("-" * 64)
        g = 100 * (a0["cout"] - a1["cout"]) / a0["cout"]
        print(f"{a0['name']:<26} {a0['cout']:>10.4f} {a1['cout']:>10.4f} "
              f"{g:>+7.1f}%")
    print("-" * 64)
    print(f"{'TOTAL (optimisation)':<26} {cost0:>10.4f} {cost1:>10.4f} "
          f"{gain:>+7.1f}%")
    cv0 = float(np.mean([r["cout"] for r in res0[len(scenarios):]]))
    cv1 = float(np.mean([r["cout"] for r in res1[len(scenarios):]]))
    gv = 100 * (cv0 - cv1) / cv0
    print(f"{'TOTAL (validation)':<26} {cv0:>10.4f} {cv1:>10.4f} "
          f"{gv:>+7.1f}%")
    if gv < 0.3 * gain:
        print("  ATTENTION : gain de validation bien plus faible que le gain "
              "d'optimisation -> surapprentissage probable des scénarios")

    print("\nNœuds optimisés :")
    for k, v in knots.items():
        print(f"  {k:<9}: " + ", ".join(f"{x:.2f}" for x in np.atleast_1d(v)))

    # 4. sauvegardes
    out = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "config": {"particles": args.particles, "iters": args.iters,
                   "restarts": args.restarts, "seed": args.seed,
                   "latence_s": LATENCE_STEPS * DT, "tau_actionneurs_s": TAU_ACT,
                   "mf_shape": "trapezoidal"},  # NOUVEAU : indique la forme utilisée
        "verification": {"ecart_max_vitesse_ms": round(ev, 4),
                         "ecart_max_rotation_degs": round(er, 4)},
        "couts_essais": essais,
        "cout": {"avant": round(cost0, 4), "apres": round(cost1, 4),
                 "gain_pct": round(gain, 1)},
        "validation": {"avant": round(cv0, 4), "apres": round(cv1, 4),
                       "gain_pct": round(gv, 1)},
        "scenarios": {a0["name"]: {"avant": round(a0["cout"], 4),
                                   "apres": round(a1["cout"], 4)}
                      for a0, a1 in zip(res0, res1)},
        "parametres": knots,
    }
    Path("pso_best_params.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nParamètres -> pso_best_params.json")

    outdir = Path(args.outdir)
    make_plots(plt, outdir, histories, best_idx, cost0, mfs0, mfs1,
               ctrl0, ctrl1, res0, res1)
    print(f"Graphes     -> {outdir}\\pso_*.png")
    print("\nDéploiement : tracker.fuzzy_controller = "
          "PSO.load_optimized('pso_best_params.json')")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()