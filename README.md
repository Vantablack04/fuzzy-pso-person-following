<p align="center">
  <img src="docs/media/banner.svg" alt="Fuzzy × PSO : un essaim de particules règle le contrôleur flou d'un robot qui suit une personne" width="100%">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Logique floue" src="https://img.shields.io/badge/contr%C3%B4le-Mamdani%205%C3%975-a855f7">
  <img alt="PSO" src="https://img.shields.io/badge/optimisation-PSO%2015%20param%C3%A8tres-22d3ee">
  <img alt="Validation" src="https://img.shields.io/badge/validation-simulation-f59e0b">
  <img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-22c55e">
</p>

# Apprendre à un robot à suivre quelqu'un, sans le perdre ni le bousculer

Un robot mobile de service doit suivre une personne à 1,5 m avec **une seule caméra**. Deux échecs possibles :
la perdre de vue, ou s'approcher trop près. Le contrôleur flou dont nous sommes partis venait d'un projet de
groupe à l'EIDIA. Il marchait, mais il était réglé à la main, et dès que la personne sortait un peu du champ de
la caméra, le robot décrochait.

Pendant notre stage au laboratoire LMSD, nous avons confié le réglage de ses **15 paramètres** à un essaim
particulaire (PSO), **sans toucher à ses 25 règles** : la logique du contrôleur reste lisible et explicable,
seules les frontières de ses ensembles flous bougent.

<p align="center">
  <img src="docs/media/avant-apres-pso.gif" alt="Animation : à gauche le contrôleur d'origine perd la personne dès qu'elle traverse ; à droite le contrôleur réglé par PSO tourne à temps et la garde dans son champ de vision" width="100%">
</p>
<p align="center"><sub>
  Ce n'est pas un montage : l'animation rejoue la simulation de <code>src/PSO.py</code>
  (<a href="scripts/render_demo_gif.py">script</a>). Même trajectoire, même bruit, même latence.
  À gauche, la personne sort du champ et le robot s'arrête ; à droite, il anticipe et ne la lâche plus.
</sub></p>

> **En simulation sur 6 scénarios, le coût de suivi baisse de 92 % à l'entraînement et de 95 % en validation,
> avec 0 perte de cible et 0 collision.** Le coût combine l'erreur de distance, l'erreur d'angle, les à-coups,
> les pertes de cible et les collisions. L'essai sur un vrai robot reste à faire.

📄 **[Rapport de stage (PDF)](docs/Rapport_de_stage_LMSD.pdf)** ·
🕹️ **[Démo interactive sur le portfolio](https://vantablack04.github.io/portfolio/#flagship)** ·
🇬🇧 **[English summary](#english-summary)**

---

## En chiffres

| | Avant (réglage manuel) | Après PSO | |
|---|---:|---:|---:|
| Coût moyen, 4 scénarios d'entraînement | 17,92 | **1,49** | **−92 %** |
| Coût moyen, 2 scénarios jamais vus | 26,77 | **1,23** | **−95 %** |
| Cible perdue, scénarios les plus durs | 26 à 90 % du temps | **0 %** | |
| Collisions | | **0** | |

Détail par scénario (coût, plus bas = mieux) :

| Scénario | Avant | Après |
|---|---:|---:|
| Aller-retour | 22,46 | 1,25 |
| Traversée latérale *(l'animation ci-dessus)* | 40,10 | 1,34 |
| Virage en L | 4,08 | 1,56 |
| Zigzag | 5,06 | 1,82 |
| Diagonale *(validation)* | 3,00 | 1,18 |
| Traversée inverse *(validation)* | 50,54 | 1,28 |

## Comment ça marche

![La caméra mesure la distance et l'angle de la personne, le contrôleur flou calcule la vitesse et la rotation, le robot se déplace et la scène change. Le PSO règle hors ligne les 15 paramètres du contrôleur.](docs/figures/architecture.png)

1. **Percevoir.** Une caméra monoculaire suffit : YOLOv8-pose repère le torse de la personne, Depth Anything V2
   estime la profondeur à cet endroit, et le modèle sténopé de la caméra donne l'angle (`src/V2_1.py`).
2. **Décider.** Un contrôleur de Mamdani à deux entrées (distance, angle) et deux sorties (vitesse, rotation),
   25 règles, inférence min-max et défuzzification par centroïde (`src/fuzzy.py`). Une couche de sécurité
   sature, lisse et coupe tout sous 0,8 m.
3. **Optimiser, hors ligne.** Un PSO *global-best* cherche les 15 nœuds des partitions floues (`src/PSO.py`) :
   - 24 particules, 40 itérations, 3 essais indépendants, inertie décroissante de 0,9 à 0,4, c1 = 1,6, c2 = 1,8 ;
   - la particule n°0 est le contrôleur d'origine : le résultat ne peut pas être pire que le point de départ ;
   - un encodage compact garantit des partitions toujours valides (couverture complète, ordre, symétrie) ;
   - chaque particule est jugée dans une simulation qui reproduit les défauts de la vraie chaîne : champ de
     vision de ±33°, 0,3 s de latence, bruit de mesure, actionneurs du premier ordre.
4. **Rester honnête.** Le bruit est tiré une fois par scénario et rejoué à l'identique pour chaque particule
   (*Common Random Numbers*) : le coût est déterministe et l'optimisation reproductible. Deux scénarios de
   validation restent à l'écart pour détecter le surapprentissage.

Pour tenir les milliers d'évaluations, l'inférence `skfuzzy` est remplacée pendant l'optimisation par un moteur
Mamdani vectorisé. Son équivalence avec le contrôleur d'origine est vérifiée à chaque lancement : écart maximal
de 0,003 m/s en vitesse et de 0,009 °/s en rotation.

## Ce que l'optimiseur a appris

<table>
  <tr>
    <td width="50%"><img src="docs/figures/convergence_mixte.png" alt="Courbes de convergence du PSO : le coût passe de 17,9 à 1,49"></td>
    <td width="50%"><img src="docs/figures/surfaces_mixte.png" alt="Surfaces de commande vitesse et rotation avant et après PSO"></td>
  </tr>
  <tr>
    <td><b>Convergence.</b> Le meilleur essai atteint 1,49 en une vingtaine d'itérations ; les deux autres
    s'arrêtent plus haut, d'où l'intérêt de relancer plusieurs essais.</td>
    <td><b>Surfaces de commande.</b> Après PSO, la rotation sature plus tôt quand la personne s'écarte du
    centre : le robot tourne franchement avant qu'elle ne sorte du champ.</td>
  </tr>
  <tr>
    <td><img src="docs/figures/mfs_mixte.png" alt="Fonctions d'appartenance avant et après PSO"></td>
    <td><img src="docs/figures/trajectoires_mixte.png" alt="Trajectoires du robot vues de dessus sur les 6 scénarios, avant et après PSO"></td>
  </tr>
  <tr>
    <td><b>Fonctions d'appartenance.</b> Les ensembles d'angle se resserrent dans ±20° : au-delà, l'écart
    compte comme « extrême » et le robot tourne fort, bien avant le bord du champ de vision (±33°). En distance,
    « très loin » commence à 5 m au lieu de 7,5 m.</td>
    <td><b>Trajectoires.</b> Vue de dessus des 6 scénarios : en bleu après PSO, le robot colle à la personne,
    là où l'ancien réglage décroche.</td>
  </tr>
</table>

Nous avons aussi comparé deux modélisations :

| Approche | Coût avant | Coût après | Gain entraînement | Gain validation |
|---|---:|---:|---:|---:|
| Trapèzes uniquement (`PSO_trapeze.py`) | 13,09 | 1,663 | −87 % | −94,7 % |
| Trapèzes et triangles, fidèle à l'original (`PSO.py`) | 17,92 | **1,490** | **−92 %** | **−95,4 %** |

L'approche mixte gagne de 9 à 12 %. Un indice nous a mis sur la piste : avec des trapèzes seuls, l'optimiseur
rétrécissait systématiquement leurs plateaux pour retrouver des triangles.

## Limites, en toute transparence

- **Tout est validé en simulation**, pas encore sur un robot réel.
- Seulement 2 scénarios de validation, de la même famille de trajectoires, avec un bruit gaussien stationnaire.
- La vitesse humaine réelle (jusqu'à 1,4 m/s) et les occlusions ne sont pas modélisées.
- Prochaines étapes : plus de scénarios de validation, *domain randomization* (latence, constante de temps,
  bruit), validation croisée, puis essais sur robot.

## Reproduire les résultats

L'optimisation tourne sur n'importe quel ordinateur, sans caméra ni GPU.

```bash
git clone https://github.com/Vantablack04/fuzzy-pso-person-following.git
cd fuzzy-pso-person-following
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cd src
```

```bash
python PSO.py --quick --no-show   # essai rapide, quelques secondes
python PSO.py --no-show           # optimisation complète (approche mixte), ~1 min
python PSO_trapeze.py --no-show   # approche trapézoïdale
```

Les scripts écrivent `pso_best_params.json` dans le dossier courant et leurs graphes dans `pso_results/`.
La version complète redonne exactement le coût final de 1,4898.

Pour régénérer l'animation du README depuis la racine du dépôt : `python scripts/render_demo_gif.py`.

**Boucle caméra en temps réel.** `fuzzy_pso.py` branche le contrôleur optimisé sur la webcam et peut afficher
l'ancienne commande en parallèle (`--compare`). Il lui faut en plus les dépendances de perception
(`pip install opencv-python torch ultralytics transformers`) et le module de profondeur `V2.py`, importé par
`V2_1.py` mais pas encore publié ici. Pensez aussi à recalibrer la focale (`--focal` ou `distance_calib.json`)
pour chaque nouvelle caméra.

Brancher le contrôleur optimisé dans votre propre boucle :

```python
from fuzzy import RobotTracker
from PSO import load_optimized

tracker = RobotTracker(focal_px=985)  # ou hfov_deg=62
tracker.fuzzy_controller = load_optimized("pso_best_params.json")
```

## Organisation du dépôt

```
src/
  V2_1.py            perception : distance et angle de la personne
  fuzzy.py           contrôleur de Mamdani et couche de sécurité (RobotTracker)
  PSO.py             optimisation, approche mixte trapèzes/triangles
  PSO_trapeze.py     optimisation, approche trapézoïdale
  fuzzy_pso.py       boucle temps réel avec le contrôleur optimisé
  pso_best_params.json   les 15 paramètres retenus et le bilan chiffré
scripts/
  render_demo_gif.py     génère l'animation avant/après du README
docs/
  Rapport_de_stage_LMSD.pdf
  figures/           convergence, fonctions d'appartenance, surfaces, trajectoires
  media/             bannière et animation
```

## Contexte et remerciements

Stage de recherche de deux mois (30 juin – 30 août 2026) au **Laboratoire des Mathématiques et de Science des
Données (LMSD)** de l'Université Sidi Mohamed Ben Abdellah de Fès, dans le cadre du cycle ingénieur
Robotique & Cobotique de l'UEMF (EIDIA). Merci à **M. Karim ELMOUTAOUKIL** pour son encadrement.

Le contrôleur initial vient du projet de suivi de personne mené en groupe à l'EIDIA : ce stage en est la suite
logique.

### Auteurs

Travail en binôme :

- **Fortune NGOMA**, élève ingénieur en Robotique & Cobotique, UEMF ·
  [GitHub](https://github.com/Vantablack04) · [LinkedIn](https://www.linkedin.com/in/fortune-ngoma-292124363) ·
  [Portfolio](https://vantablack04.github.io/portfolio/)
- **Lacina SIDIBE**, élève ingénieur en Robotique & Cobotique, UEMF ·
  [GitHub](https://github.com/lacinasidibe114-sudo)

## English summary

Offline particle swarm optimization (PSO) of the 15 membership-function parameters of a Mamdani fuzzy controller
for monocular person following (Depth Anything V2 + YOLOv8-pose). The 25-rule base is left untouched. Candidates
are scored in a deterministic closed-loop simulation that injects the real perception defects (±33° field of view,
0.3 s latency, measurement noise, first-order actuators); Common Random Numbers make every run reproducible.
Tracking cost drops by 92 % on the 4 training scenarios and by 95 % on 2 held-out scenarios, with no target loss
and no collision. Results are **simulation-only**: real-robot validation is the next step.

## Licence et citation

Code sous licence [MIT](LICENSE). Les dépendances tierces (Ultralytics YOLOv8, Depth Anything V2, scikit-fuzzy)
gardent leurs propres licences. Pour citer ce travail, GitHub propose le bouton « Cite this repository »
(fichier [`CITATION.cff`](CITATION.cff)).
