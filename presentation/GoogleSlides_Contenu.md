# FlyScope — Présentation stage ECOBIO (contenu pour Google Slides, v2)

10 slides, en français. Pour chaque slide : coller le **titre**, le **sous-titre**, les **puces** et insérer l'**image** indiquée. Fichiers images fournis à côté.

---

## Slide 1 — Titre
**Titre :** FlyScope — Mesure automatique du CCRT chez la drosophile
**Sous-titre :** Annotation guidée de grilles de puits et modèles de récupération coma → réveil
**Pied :** Stage ECOBIO · Présentation au tuteur de stage · github.com/Hyzyth/ECOBIO_Internship · app web locale (Flask) + pipeline ML

## Slide 2 — Données et problématique
**Titre :** Données et problématique
**Sous-titre :** Une espèce par grille, un individu par puits, une séquence d'images par manipulation
**Puces :**
- 3 espèces : D. melanogaster, D. suzukii, Zaprionus (arrivée en 2ᵉ partie de stage)
- Grille de 61 puits filmée par le dessus ; certains puits sont vides
- Séquence d'images ordonnées dans le temps (acquisition régulière)
- CCRT = temps entre le coma et la première frame « réveillé » observée
- Enjeu : annoter frame par frame à la main est long et subjectif
**Image :** `grid.jpg` à droite

## Slide 3 — Vue d'ensemble
**Titre :** Vue d'ensemble : une application + un pipeline de modèles
**Colonne gauche — App web locale (python app.py, Flask) :**
- 4 étapes guidées : Images → Wells → Review → Export
- Pages CCRT, Egg counting et Pose annotation (/pose)
- Exports : rapport humain, analyse machine, dataset training/test, backup JSON
- Prédictions d'un modèle entraîné, corrections manuelles séparées
**Colonne droite — Pipeline ML (package flyscope/ + outils tools/) :**
- 3 approches comparées : ResNet-18, Pose SLEAP + forêts, DeepEthogram (flux optique + temporel)
- Baselines : les 2 CNN originales fournies
- Validation par individu entier + early stopping
- Évaluation sur grilles test indépendantes + rapports comparatifs

## Slide 4 — Étape 2 · Détection des puits
**Titre :** Étape 2 · Détection des puits
**Sous-titre :** Contours proposés automatiquement (W1, W2, …), corrigibles à la main
**Image :** `detection.png` à gauche (capture de l'app avec puits détectés)
**Puces :**
- Suggestion automatique des bordures, même puits coupés ou peu contrastés
- Corrections manuelles : déplacer, redimensionner, dessiner, supprimer (IDs stables)
- Alignement de la séquence sur la première frame
- Approbation des bordures stables sur toute la fenêtre d'analyse

## Slide 5 — Étape 3 · Annotation guidée (Review)
**Titre :** Étape 3 · Annotation guidée (Review)
**Sous-titre :** Transition coma → réveillé entre deux frames du même puits (ci-dessus)
**Image :** `transition.png` en bandeau haut
**Puces :**
- Occupancy : Empty / Single / Multiple / Obscured (Multiple invalide le CCRT)
- Labels Coma / Awake / Incertain, avec le contexte T−1, T, T+1 (pattes repliées → mouche debout)
- Playback, slider de frames, undo et plages de labels pour les longues séquences
- Deux rapports : humain (1ʳᵉ frame Awake, CCRT en secondes) et machine (probabilités brutes + décisions)

## Slide 6 — Trois approches comparées — et le transfert de pose
**Titre :** Trois approches comparées — et le transfert de pose
**Sous-titre :** Pré-entraînement anatomique SLEAP sur un dataset public (image ci-contre)
**Image :** `SLEAP.png` (ou `sleap_big.png` agrandi) à droite
**Puces :**
- ResNet-18 sur l'image du puits masqué
- DeepEthogram : flux optique entre frames + classifieur temporel
- Pose SLEAP (8 nœuds) + forêts aléatoires pour l'état et l'occupancy
- Transfert de pose décevant sur nos puits : PCK@5% = 52,2% sur la source, pattes seules : 12–40,7%
- Hypothèse « wall » : mouche de côté, pattes étendues, prise pour un contact au bord du puits
- Remède : fine-tuning de la pose sur de vraies mouches annotées dans l'app (page /pose)

## Slide 7 — Résultats sur grille test indépendante (Ts1)
**Titre :** Résultats sur grille test indépendante (Ts1)
**Sous-titre :** 60 récupérations humaines exactes · critère d'acceptation : ≥95% d'entre elles (≥57/60) estimées à ±5 frames
**Tableau (7 lignes × 6 colonnes) :**

| Run | Modèle | Accuracy frames | ±5 frames | ±8 frames | Réveils manqués |
|---|---|---|---|---|---|
| 1 | ResNet-18 | 81,6% | 12/60 | 12/60 | 0 |
| 1 | DeepEthogram | 71,7% | 3/60 | 3/60 | 0 |
| 1 | SLEAP + RF | 56,0% | 0/60 | 0/60 | 0 |
| 2 | ResNet-18 | 87,6% | 29/60 | 31/60 | 2 |
| 2 | DeepEthogram | 77,9% | 0/60 | 0/60 | 60 (abstention) |
| 2 | SLEAP + RF | 58,9% | 0/60 | 0/60 | 60 (abstention) |

**Puces :**
- Le critère (≥57/60 à ±5 frames) n'est atteint par aucune des 75 évaluations figées : 45 au 1ᵉʳ run (3 architectures × 15 sélections) + 30 au 2ᵉ (3 × 10)
- Biais de scoring corrigé entre les deux runs : MAE 32,9 → 85,7 frames sur les mêmes prédictions (ResNet)
- Run 2, modèles temporel/pose : abstention « no_safe_candidate » plutôt qu'une mauvaise confirmation

## Slide 8 — Les jalons du stage
**Titre :** Les jalons du stage
**Sous-titre :** De l'annotation manuelle guidée à l'inférence efficace, en 6 étapes
**Frise (6 blocs numérotés 1 à 6, sans numéros de PR) :**
1. Workflow de revue : images, séquences, alignement, détection des puits
2. Puits coupés et puits individuels détectés, exports training, rapports réutilisables
3. Rapports CCRT corrigés (humain vs machine) + CNN originales en baseline
4. 3 modèles entraînables côte à côte, environnement GPU unifié (Blackwell)
5. Séquences longues, bordures externes complètes, logs live + cache d'entraînement
6. Diagnostic anatomie du CCRT + inférence efficace (arrêt après réveil confirmé)

## Slide 9 — Live demo — l'interface FlyScope
**Titre :** Live demo — l'interface FlyScope
**Sous-titre :** Lancement : python app.py → http://127.0.0.1:5000
**Puces (à dérouler en direct) :**
- Étape 1 · Images : importer la séquence, régler l'intervalle d'acquisition, reprendre un projet (backup JSON)
- Étape 2 · Wells : suggestion auto des bordures → corrections → approbation sur la séquence
- Étape 3 · Review : labels Coma/Awake avec contexte T−1/T/T+1 + prédictions d'un modèle (optionnel)
- Étape 4 · Export : rapport humain ZIP, analyse machine ZIP, dataset training/test, sauvegarde
- Page /pose : annotation anatomique pour fine-tuner le modèle de pose
- Page Egg counting : prête pour la prochaine tâche (comptage d'œufs)

## Slide 10 — Bilan et perspectives
**Titre :** Bilan et perspectives
**3 colonnes — Bilan :**
- Annotation guidée complète : puits, review, exports reproductibles
- 3 approches comparées sur les mêmes données, validation par individu
- Rapports honnêtes : abstention plutôt que faux réveils
**Limites connues :**
- Aucun puits Empty annoté
- ~12 Go de VRAM (GPU Blackwell)
- Zaprionus récente ; pas de reproductibilité bit-à-bit sur GPU
**Perspectives :**
- Comptage d'œufs (page prête, format à venir)
- Fine-tuning de la pose sur mouches overhead
- Grille test fraîche pour une évaluation non biaisée + inter-espèces
