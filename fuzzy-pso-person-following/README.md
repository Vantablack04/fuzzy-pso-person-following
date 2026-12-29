# Optimisation par essaim particulaire (PSO) d'un contrôleur flou pour le suivi de personne

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)
![Statut](https://img.shields.io/badge/validation-simulation-orange)

> **EN — Summary.** Offline particle swarm optimization (PSO) of the 15 membership-function parameters of a
> Mamdani fuzzy controller for monocular person following (Depth Anything V2 + YOLOv8-pose), evaluated in a
> deterministic closed-loop simulation that injects the real perception defects (±33° field of view, 0.3 s latency,
> measurement noise, actuator dynamics). Common Random Numbers make every run fully reproducible.
> Results are **simulation-only** (no real-robot validation yet).

Travail réalisé **en binôme** (Fortune NGOMA et Lacina SIDIBE) lors d'un stage de recherche de deux mois
(30 juin – 30 août 2026) au **Laboratoire des Mathématiques et de Science des Données (LMSD)**, Université Sidi
Mohamed Ben Abdellah de Fès, dans le cadre du cycle ingénieur Robotique & Cobotique de l'UEMF (EIDIA).
Rapport complet : [`docs/Rapport_de_stage_LMSD.pdf`](docs/Rapport_de_stage_LMSD.pdf).

<!-- DÉMO : ajouter ici un GIF ou le lien de la vidéo de démonstration -->

## Problème

Un robot mobile de service doit suivre un opérateur à une distance de confort (1,5 m) sans le perdre de vue ni le
heurter. Avec une seule caméra monoculaire, la chaîne réelle impose un champ de vision limité (±33°), une latence
d'environ 0,3 s, du bruit de mesure et une dynamique d'actionneurs. Le contrôleur flou initial était réglé à la main,
sans garantie d'optimalité vis-à-vis de cette chaîne complète.

**Objectif :** optimiser automatiquement les fonctions d'appartenance du contrôleur, **sans modifier sa base de
25 règles**, pour qu'il reste performant dans les conditions réelles de perception.

## Approche

```
Perception (V2_1.py)            Commande floue (fuzzy.py)          Action
Depth Anything V2 + YOLOv8-pose  -->  Mamdani 5x5, min-max, centroïde  -->  Robot unicycle
distance + azimut de la cible        MF optimisées par PSO                   saturation, lissage,
                                                                             arrêt d'urgence < 0,8 m
                  Optimisation hors ligne : PSO.py / PSO_trapeze.py
   (simulation : FOV ±33°, latence 0,3 s, actionneurs 1er ordre, bruit reproductible par CRN)
```

- **Perception monoculaire** : profondeur métrique (Depth Anything V2) échantillonnée au torse détecté par
  YOLOv8-pose ; l'angle vient du modèle sténopé de la caméra.
- **Contrôleur** : système de Mamdani à deux entrées (distance, angle) et deux sorties (vitesse, rotation),
  base de 25 règles.
- **PSO global-best** sur **15 paramètres** (nœuds des partitions floues) : 24 particules, 40 itérations,
  3 essais indépendants, inertie décroissante de 0,9 à 0,4, c1 = 1,6, c2 = 1,8. La particule n°0 est le contrôleur
  de référence, donc l'optimum ne peut pas être pire que le point de départ.
- **Encodage compact** garantissant des partitions toujours valides (couverture complète, ordre, symétrie).
- **Fonction de coût** : erreur de distance, erreur d'angle (poids 2), à-coups, perte de cible (poids 6),
  collision (poids 60), moyennée sur 4 scénarios d'entraînement ; 2 scénarios de validation tenus à l'écart.
- **Common Random Numbers** : bruit tiré une fois par scénario et rejoué à l'identique pour chaque particule,
  ce qui rend le coût déterministe et l'optimisation reproductible.
- **Deux modélisations comparées** : fonctions d'appartenance entièrement trapézoïdales (`PSO_trapeze.py`) et mixtes
  trapèzes/triangles, fidèles au contrôleur original (`PSO.py`).

## Résultats (simulation)

| Approche | Coût avant | Coût après | Gain entraînement | Gain validation |
|---|---|---|---|---|
| Trapézoïdale | 13,09 | 1,663 | −87 % | −94,7 % |
| Mixte trapèzes/triangles | 17,92 | 1,490 | −92 % | −95,4 % |

- 0 perte de cible et 0 collision sur les 6 scénarios, contre 26 à 90 % de perte de cible pour la référence
  sur les scénarios les plus sévères.
- L'approche mixte fait mieux que la trapézoïdale de 9 à 12 % : l'optimiseur rétrécissait systématiquement les
  plateaux des trapèzes pour retrouver des formes triangulaires.
- Pas de surapprentissage observé : le gain de validation est du même ordre que celui d'entraînement.
- Reproductibilité : la ré-exécution de `PSO.py` redonne exactement le coût final 1,4898.
- Le moteur d'inférence vectorisé utilisé pour l'optimisation reste équivalent au contrôleur `skfuzzy` d'origine
  (écart maximal 0,003 m/s en vitesse et 0,009 °/s en rotation).

FIGURES : docs/figures/convergence_mixte.png, mf_avant_apres_mixte.png, etc.

## Limites

- **Validation en simulation uniquement** : pas encore d'essai sur robot réel.
- Seulement 2 scénarios de validation, issus de la même famille de trajectoires et d'un bruit gaussien stationnaire.
- La vitesse humaine réelle (jusqu'à 1,4 m/s) et les occlusions de détection ne sont pas modélisées.
- Pistes : jeu de validation élargi, *domain randomization* (latence, constante de temps, bruit), validation croisée
  sur les scénarios, essais sur robot.

## Installation et utilisation

```bash
git clone https://github.com/Vantablack04/fuzzy-pso-person-following.git
cd fuzzy-pso-person-following
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# Optimisation (approche mixte) puis (approche trapézoïdale)
python src/PSO.py
python src/PSO_trapeze.py

# Boucle temps réel (webcam ou vidéo) avec comparaison ancien / nouveau contrôleur
python src/fuzzy_pso.py --compare
```

Intégration du contrôleur optimisé :

```python
from fuzzy import RobotTracker
from PSO import load_optimized

tracker = RobotTracker(focal_px=985)  # ou hfov_deg=62
tracker.fuzzy_controller = load_optimized("pso_best_params.json")
```

Penser à recalibrer la focale (`--focal` ou `distance_calib.json`) pour chaque nouvelle caméra.

## Structure du dépôt

```
src/        V2_1.py (perception), fuzzy.py (contrôleur), PSO.py, PSO_trapeze.py, fuzzy_pso.py
results/    paramètres optimisés, courbes de convergence
docs/       rapport de stage, figures
CITATION.cff, CHANGELOG.md, LICENSE
```

## Contexte et crédits

Ce travail prolonge le projet de suivi de personne par contrôleur de Mamdani réalisé en groupe à l'EIDIA, dont
provient le contrôleur initial. Encadrement : M. Karim ELMOUTAOUKIL (LMSD).
Dépendances tierces : Ultralytics YOLOv8, Depth Anything V2, scikit-fuzzy ; leurs licences respectives s'appliquent.

## Licence

Code sous licence MIT (voir `LICENSE`).

## Auteurs

- **Fortune NGOMA** : élève ingénieur en Robotique & Cobotique, UEMF ·
  [GitHub](https://github.com/Vantablack04) · [LinkedIn](https://www.linkedin.com/in/fortune-ngoma-292124363)
- **Lacina SIDIBE** : élève ingénieur en Robotique & Cobotique, UEMF
  [GitHub](https://github.com/lacinasidibe114-sudo)
