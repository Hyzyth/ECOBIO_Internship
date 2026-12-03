# Cheat-sheet — Présentation FlyScope (ce qu'il faut dire / retenir par slide)

## Lexique rapide (les termes qui peuvent bloquer)

- **CCRT** = *Coma-to-Recovery Time* : temps entre le coma d'une drosophile et sa première frame « réveillée ». C'est la mesure biologique visée.
- **Grille / puits** : plaque de 61 puits, un individu par puits, filmée par le dessus. Une espèce par grille (melanogaster, suzukii, Zaprionus).
- **Frame** = une image de la séquence temporelle.
- **Occupancy** = ce qu'il y a dans le puits : Empty (vide), Single (1 mouche), Multiple (>1, invalide le CCRT), Obscured (caché).
- **T−1 / T / T+1** : en annotant la frame T, l'appli montre aussi les frames juste avant et après pour juger le mouvement.
- **PCK@5%** = *Percentage of Correct Keypoints* : proportion des points anatomiques prédits qui tombent à moins de 5 % de la diagonale de l'image d'un point annoté à la main. 52,2 % = seule la moitié des points sont "au bon endroit" ; les pattes sont les plus mauvaises (12–40,7 %).
- **±5 frames** : le réveil estimé par le modèle est compté bon s'il est à moins de 5 images de la vérité humaine (le critère d'acceptation : ≥ 57/60 réveils à ±5 frames).
- **MAE** = erreur absolue moyenne (en frames) entre réveil estimé et réveil annoté — sur les réveils détectés seulement.
- **Run 1 / Run 2** : deux campagnes d'évaluation figées. Le run 2 profite des corrections faites entre les deux (meilleur scoring, réglages de confirmation).
- **75 évaluations** = toutes les variantes figées et re-scorées : 45 au run 1 (3 architectures × 15 sélections de données) + 30 au run 2 (3 × 10). Le tableau du slide 7 n'en montre que les 6 "pleine grille".
- **no_safe_candidate / abstention** : le modèle préfère dire « incertain » plutôt que de confirmer un réveil qu'il ne peut pas valider. C'est un choix honnête, pas un bug.
- **Hypothèse « wall »** : une mouche de côté avec les pattes étendues ressemble visuellement à une mouche qui touche le bord du puits → le modèle confond. D'où l'idée de fine-tuner la pose sur nos vraies images.
- **Fine-tuning** : réentraîner un modèle déjà pré-entraîné (ici la pose SLEAP) sur nos propres données annotées (page /pose).
- **Validation par individu entier** : on valide sur des mouches jamais vues à l'entraînement, pas sur des frames d'une même mouche (sinon le modèle mémorise).
- **Early stopping** : on arrête l'entraînement quand la validation ne s'améliore plus et on garde le meilleur modèle.
- **ResNet-18 / DeepEthogram / SLEAP+RF** : les 3 approches — CNN directe sur le puits ; pipeline flux optique + temporel ; pose anatomique + forêts aléatoires.

## Slide par slide — points à dire

1. **Titre** — Accroche : mesurer automatiquement le temps de réveil après coma (CCRT) de drosophiles filmées une par une. J'ai fait une appli d'annotation + un pipeline de modèles.
2. **Données** — 3 espèces, 61 puits/grille, séquences temporelles. L'annotation manuelle est le goulot d'étranglement.
3. **Vue d'ensemble** — Appli web locale (4 étapes guidées + exports) d'un côté, pipeline ML reproductible de l'autre (3 approches, validation propre, test sur grille indépendante).
4. **Détection des puits** — L'appli propose les 61 bordures automatiquement (image), l'humain corrige et approuve. IDs stables = on peut suivre un puits sur toute la séquence.
5. **Annotation** — Labels Coma/Awake/Incertain avec contexte T−1/T/T+1 (l'image montre la transition). Deux rapports : lisible (humain) et brut (machine).
6. **Modèles + pose** — 3 approches comparées + CNN originales en baseline. Le transfert de pose SLEAP (dataset public, image) échoue sur nos images vue du dessus (PCK 52 %, pattes ~12–40 %) → page /pose pour fine-tuner sur nos mouches.
7. **Résultats** — Grille test Ts1 : 61 mouches, 60 réveils annotés. Critère ≥57/60 à ±5 frames : **aucun modèle ne l'atteint** (même sur les 75 évaluations complètes). Run 2 meilleur que run 1 (ResNet 87,6 %, 29/60 à ±5). Les modèles complexes s'abstiennent honnêtement en run 2. Biais de scoring corrigé entre les runs (MAE 32,9 → 85,7 sur les mêmes prédictions).
8. **Jalons** — 6 étapes du stage : revue de base → détection robuste + exports → rapports corrigés + baselines → 3 modèles + GPU unifié → passage à l'échelle (logs live, cache) → diagnostic anatomie + inférence efficace.
9. **Démo** — Lancer `python app.py`, parcourir les 4 étapes en direct, montrer /pose et la page Egg counting (vide, prochaine tâche).
10. **Bilan** — Appli complète et reproductible, comparaison honnête des modèles (abstention plutôt que faux réveils). Limites : pas de puits Empty annotés, 12 Go VRAM, Zaprionus récente. Suite : comptage d'œufs, fine-tuning pose, évaluation sur grille test fraîche.

## Questions pièges du tuteur — réponses courtes

- **« Pourquoi le ResNet simple gagne-t-il ? »** — Des milliers de frames d'une même mouche ne sont pas des individus indépendants : les modèles complexes mémorisent. On valide par individu entier pour limiter ça.
- **« C'est quoi exactement le 57/60 ? »** — 95 % des 60 réveils humains de Ts1 doivent être estimés à ±5 frames ; 95 % de 60 = 57.
- **« Pourquoi 75 évaluations ? »** — Toutes les variantes figées : 45 (run 1) + 30 (run 2), re-scorées avec le même scorer corrigé.
- **« Le transfert SLEAP a raté, pourquoi ? »** — Dataset source = vue de côté, comportement de parade ; nos images = vue du dessus, mouches comateuses. La pose des pattes ne transfère pas (PCK pattes 12–40,7 %).
- **« Et le comptage d'œufs ? »** — Tâche suivante du stage : la page existe dans l'appli mais reste un squelette en attendant le vrai format de données.
