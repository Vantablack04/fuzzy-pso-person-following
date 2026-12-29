# Optimisation par essaim particulaire (PSO) d'un contrôleur flou pour le suivi de personne par un robot mobile

Un robot mobile suit une personne à 1,5 m avec une seule caméra. Il ne doit ni la perdre de vue, ni la heurter. Son contrôleur flou était réglé à la main : nous avons confié le réglage de ses 15 paramètres à un essaim particulaire (PSO), sans toucher à ses 25 règles.

**Résultat, en simulation sur 6 scénarios : coût de suivi réduit de 92 % à l'entraînement et de 95 % en validation, sans perte de cible ni collision.** Ce coût combine l'erreur de distance, l'erreur d'angle, les à-coups, les pertes de cible et les collisions. L'essai sur un vrai robot reste à faire.

## Pour aller plus loin

- **[Rapport de stage (PDF)](fuzzy-pso-person-following/docs/Rapport_de_stage_LMSD.pdf)**
- **[Code Python](fuzzy-pso-person-following/src)** : perception, contrôleur flou et optimisation
- **[README détaillé](fuzzy-pso-person-following/README.md)** : méthode, résultats, limites, résumé en anglais et installation (à lancer depuis le sous-dossier `fuzzy-pso-person-following`)
- **[Démo interactive](https://vantablack04.github.io/portfolio/)** : sur le portfolio de Fortune NGOMA

## Comment ça marche

![La caméra mesure la distance et l'angle de la personne, le contrôleur flou calcule la vitesse et la rotation, le robot se déplace et la scène change. Le PSO règle hors ligne les 15 paramètres du contrôleur.](fuzzy-pso-person-following/docs/figures/architecture.png)

L'optimisation se fait hors ligne, dans une simulation qui reproduit les défauts réels : champ de vision limité à ±33°, 0,3 s de latence, bruit de mesure et retard des actionneurs.

## Contexte

Stage de recherche de deux mois (30 juin – 30 août 2026) au Laboratoire des Mathématiques et de Science des Données (LMSD), Université Sidi Mohamed Ben Abdellah de Fès, encadré par M. Karim ELMOUTAOUKIL.

Travail en binôme, dans le cadre du cycle ingénieur Robotique & Cobotique de l'UEMF :

- **Fortune NGOMA** : [GitHub](https://github.com/Vantablack04) · [LinkedIn](https://www.linkedin.com/in/fortune-ngoma-292124363)
- **Lacina SIDIBE** : [GitHub](https://github.com/lacinasidibe114-sudo)

Code sous [licence MIT](fuzzy-pso-person-following/LICENSE).
