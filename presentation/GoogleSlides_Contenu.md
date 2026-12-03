# FlyScope — Présentation stage ECOBIO (contenu pour Google Slides)

10 slides, en français. Pour chaque slide : coller le **titre**, les **puces** (niveau 1 = •, niveau 2 = –), et insérer l'**image** indiquée à l'emplacement proposé (fichiers fournis à côté : `grid.jpg`, `transition.png`, `SLEAP.png`, `grid_zoom.png`).

---

## Slide 1 — Titre
**Titre :** FlyScope — Mesure automatique du CCRT chez la drosophile
**Sous-titre :** Annotation guidée de grilles de puits et modèles de récupération coma → réveil
**Pied :** Stage ECOBIO · Présentation au tuteur de stage · Repo : github.com/Hyzyth/ECOBIO_Internship · app web locale (Flask) + pipeline ML · 17 PRs

## Slide 2 — Données et problématique
**Titre :** Données et problématique
**Sous-titre :** Une espèce par grille, un individu par puits, une séquence temporelle par manipulation
**Puces :**
- 3 espèces : D. melanogaster, D. suzukii, Zaprionus (arrivée en 2ᵉ partie de stage)
- Grille de 61 puits (36 grands + 25 petits en quinconce), filmée par le dessus ; certains puits vides
- Séquences d'images ordonnées dans le temps (acquisition régulière)
- CCRT = temps entre le coma et la première frame « réveillé » observée
- Enjeu : l'annotation manuelle frame par frame est longue et subjective
**Image :** `grid.jpg` à droite

## Slide 3 — Vue d'ensemble : une application + un pipeline de modèles
**Titre :** Vue d'ensemble : une application + un pipeline de modèles
**Colonne gauche — App web locale (python app.py, Flask, port 5000) :**
- 4 étapes guidées : 1 Images → 2 Wells → 3 Review → 4 Export
- Pages : CCRT, Egg counting (squelette) et Pose annotation (/pose)
- Exports : rapport humain ZIP, analyse machine ZIP, dataset training/test, backup JSON réutilisable
- Prédictions optionnelles d'un modèle entraîné, corrections manuelles séparées
**Colonne droite — Pipeline ML (package flyscope/ + outils tools/) :**
- 3 approches entraînées et comparées : ResNet-18, Pose SLEAP + forêts aléatoires, DeepEthogram (flux optique + temporel)
- Baselines : les 2 CNN originales fournies, conservées telles quelles
- Validation par individu entier, early stopping, sélection automatique de la politique de confirmation du réveil
- Évaluation sur grilles test indépendantes + rapports comparatifs détaillés

## Slide 4 — Étape 2 · Détection des puits
**Titre :** Étape 2 · Détection des puits
**Sous-titre :** Suggestions automatiques corrigibles, stables sur toute la séquence
**Image :** `grid_zoom.png` (zoom central de la grille) à gauche
**Puces :**
- Suggestion automatique des bordures, y compris puits coupés ou à faible contraste
- Corrections manuelles : redimensionner, déplacer, dessiner un polygone, supprimer un puits (IDs stables)
- Alignement de la séquence sur la première frame de référence
- Approbation des bordures stables sur toute la fenêtre d'analyse
- Détection restreinte à une région choisie ; mode puits unique possible

## Slide 5 — Étape 3 · Annotation guidée (Review)
**Titre :** Étape 3 · Annotation guidée (Review)
**Sous-titre :** Transition coma → réveillé entre deux frames du même puits
**Image :** `transition.png` en bandeau haut
**Puces :**
- Occupancy par puits : Empty / Single / Multiple / Obscured (Multiple invalide la mesure CCRT)
- Labels Coma / Awake / Incertain avec contexte T−1, T, T+1 (transition ci-dessus : pattes repliées → mouche debout)
- Playback, vitesse, slider de frames, undo et plages de labels pour les longues séquences
- Rapports : humain (1ʳᵉ frame Awake, CCRT en secondes si l'origine est connue) vs machine (probabilités brutes, décisions, corrections séparées)

## Slide 6 — Trois approches comparées — et le transfert de pose
**Titre :** Trois approches comparées — et le transfert de pose
**Sous-titre :** Pré-entraînement anatomique SLEAP (dataset public courtship)
**Image :** `SLEAP.png` à droite (agrandie si besoin)
**Puces :**
- ResNet-18 sur l'image du puits masqué
- DeepEthogram : flux optique entre frames + classifieur temporel (TGM)
- Pose SLEAP + forêts aléatoires (état + occupancy) — squelette 8 nœuds ci-contre
- Transfert de pose décevant sur nos puits : PCK@5% = 52,2% sur la source (pattes : 12–40,7% seulement)
- Hypothèse « wall » : mouche de côté, pattes étendues, confondue avec un contact au bord du puits
- Remède : fine-tuning de la pose sur de vraies mouches overhead annotées dans l'app (page /pose, points visibles + occlus)

## Slide 7 — Résultats sur grille test indépendante (Ts1)
**Titre :** Résultats sur grille test indépendante (Ts1)
**Sous-titre :** 61 individus, 60 récupérations humaines exactes · critère d'acceptation : ≥95% des réveils estimés à ±5 frames (soit ≥57/60)
**Tableau (6 lignes × 6 colonnes) :**

| Run | Modèle | Accuracy frames | ±5 frames | ±8 frames | Réveils manqués |
|---|---|---|---|---|---|
| 1 | ResNet-18 | 81,6% | 12/60 | 12/60 | 0 |
| 1 | DeepEthogram | 71,7% | 3/60 | 3/60 | 0 |
| 1 | SLEAP + RF | 56,0% | 0/60 | 0/60 | 0 |
| 2 | ResNet-18 | 87,6% | 29/60 | 31/60 | 2 |
| 2 | DeepEthogram | 77,9% | 0/60 | 0/60 | 60 (abstention) |
| 2 | SLEAP + RF | 58,9% | 0/60 | 0/60 | 60 (abstention) |

**Puces :**
- Aucune des 75 évaluations enregistrées n'atteint le critère d'acceptation
- Biais de scoring corrigé : MAE de 32,9 → 85,7 frames sur les mêmes prédictions (run 2, ResNet)
- Modèles temporel/pose (run 2) : abstention « no_safe_candidate » plutôt qu'une mauvaise confirmation automatique
- Leçon : des frames adjacentes d'une même mouche ne sont pas des individus indépendants

## Slide 8 — Ce qui a été construit au fil du stage
**Titre :** Ce qui a été construit au fil du stage
**Sous-titre :** 17 PRs, du workflow de revue à l'efficacité d'inférence CCRT
**Frise (6 blocs) :**
- PR #1–2 : Workflow de revue FlyScope : images, séquences, alignement, détection de puits
- PR #3–5 : Puits coupés/puits individuels, études séparées, exports training, rapports éditables
- PR #6–7 : Rapports CCRT corrigés (humain vs machine), CNN originales intégrées en baseline
- PR #8–11 : Suite de 3 modèles entraînables, environnement GPU unifié (RTX Blackwell, un seul requirements.txt)
- PR #12–14 : Séquences longues, bordures externes complètes, logs live + cache d'entraînement
- PR #15–17 : Revue guidée contextuelle, diagnostic anatomie du CCRT, efficacité d'inférence (arrêt après réveil confirmé)

## Slide 9 — Live demo — l'interface FlyScope
**Titre :** Live demo — l'interface FlyScope
**Sous-titre :** Lancement : python app.py → http://127.0.0.1:5000
**Puces (à dérouler en direct) :**
- Étape 1 · Images : importer la séquence, régler l'intervalle d'acquisition et la première frame analysée ; reprendre un projet via backup JSON
- Étape 2 · Wells : suggestion automatique des bordures → corrections manuelles → approbation sur toute la séquence
- Étape 3 · Review : labels Coma/Awake/Incertain avec contexte T−1/T/T+1, playback, et prédictions optionnelles d'un modèle entraîné
- Étape 4 · Export : rapport humain ZIP, analyse machine ZIP, dataset training/test (grille indépendante), sauvegarde de projet
- Page /pose : annotation anatomique (nœuds visibles/occlus) pour le fine-tuning du modèle de pose
- Page Egg counting : squelette prêt pour la prochaine tâche (comptage d'œufs)

## Slide 10 — Bilan et perspectives
**Titre :** Bilan et perspectives
**Colonne gauche — Bilan :**
- App d'annotation guidée complète : détection des puits, review Coma/Awake, exports reproductibles
- 3 approches comparées de façon contrôlée (validation par individu, mêmes données)
- Rapports CCRT corrigés et honnêtes : abstention explicite plutôt que faux réveils
**Colonne droite — Limites connues :**
- Aucun puits Empty annoté · ~12 Go VRAM · Zaprionus récente · pas de reproductibilité bit-à-bit sur GPU
**Perspectives :**
- Comptage d'œufs (page prête, format expérimental à venir)
- Fine-tuning de la pose sur mouches overhead, puis réentraînement des forêts
- Évaluation finale sur une grille test fraîche (non biaisée) + généralisation inter-espèces
