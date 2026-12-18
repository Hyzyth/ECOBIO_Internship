# Cheat-sheet présentation FlyScope (à garder sous les yeux, pas à projeter)

Deck : `presentation/presentation_CCRT_FlyScope.pptx` (13 slides, numérotées 2 à 13).

---

## 1. Chiffres à retenir

| Chiffre | Valeur |
|---|---|
| Grille de test (runs 3-4) | 61 individus, **53 réveils observés**, 85 965 images scorées |
| Grille de test (runs 1-2) | 60 réveils (grille différente, comparer les tendances seulement) |
| Cadence | 1 image/seconde → ±5 images = ±5 secondes |
| Images par individu | ~1 300 (runs 3-4) |
| Validation | ~12 individus réservés sur ~60, jamais utilisés pour entraîner |
| Taille entrée modèle | 128 x 128 RGB |
| Fenêtre temporelle du Temporal-CNN | **5 images causal (passé + image courante) = 5 secondes** |
| Meilleur ±5 images (run 4) | 66,0 % (DinoV2-RF) — 35/53 puits |
| Meilleure erreur moyenne (run 4) | 24 images (DeepEthogram) |
| Évolution MAE ResNet-18 | 286 → 86 → 52 → 27 images (runs 1 → 4) |

## 2. Slide par slide : quoi dire

1. **Titre** — FlyScope, stage ECOBIO/ISTIC. Logos des trois unités.
2. **Problème** — CCRT mesuré à la main, individu par individu. L'objectif est l'automatisation. (Le critère de réussite précis est volontairement abordé à l'oral.)
3. **Application** — logiciel 100 % local, annotation + correction + export. Export `.exe` sous peu.
4. **Données** — puits filmés par le dessus, 1 image/s. Règle d'or : validation sur des individus jamais vus en entraînement.
5. **Les 6 modèles** — voir fiches ci-dessous.
6. **Prétraitement** — montage 15 étapes. Montrer le cas limite (aile rognée) : on le connaît, on travaille dessus.
7. **Résultats run 3 vs 4** — DinoV2-RF détecte 53/53 réveils ; DeepEthogram a la meilleure erreur moyenne (24 images) ; aucun modèle n'est encore assez précis en timing.
8. **Évolution runs 1-4** — message principal : le prétraitement a divisé l'erreur moyenne par ~10. Attention à la nuance : grilles de test différentes entre runs 1-2 et 3-4.
9. **Courbes** — entraînement converge ; validation de ResNet remonte après l'époque 3 → on garde la meilleure époque, pas la dernière (arrêt précoce).
10. **Grad-CAM** — deux frames très proches dans le temps vues par le Temporal-CNN : « coma » 0,71 (correct) puis « awake » 0,68 (erreur). La stabilité image par image n'est pas acquise.
11. **Marche / coince** — détection OK (100 %), précision temporelle ~66 % à ±5 images (68 % à ±10).
12. **Pistes** — reste des données, `.exe`, fusion des modèles, comptage des œufs.
13. **Merci**.

## 3. Fiches modèles (questions probables)

- **ResNet-18 / ResNet-50** — CNN classique qui classe chaque image seule. 18 vs 50 = nombre de couches (plus profond = plus de capacité). ResNet-50 = meilleur compromis du run 3.
- **DinoV2 + forêt (dinov2-rf)** — DINOv2 est un modèle de Meta pré-entraîné en auto-apprentissage sur des millions d'images ; on l'utilise **gelé** (pas ré-entraîné), on extrait sa description de l'image (vecteur), et une forêt aléatoire décide. Avantage : robuste aux petites images pixelisées. Résultat : meilleure détection (100 %).
- **DeepEthogram** — 3 étapes : flot optique (mouvement), classification apparence+mouvement, puis module temporel (TGM) qui lisse dans le temps.
- **Temporal-CNN** — CNN 3D qui lit directement un **clip de 5 images consécutives** (causal : passé + présent, donc 5 secondes à 1 image/s). La temporalité est dans les convolutions 3D, pas dans un module séparé.
- **SLEAP + forêt** — estime la posture (points anatomiques), la forêt travaille sur les distances entre points. Actuellement en « abstention » : le modèle préfère ne pas confirmer automatiquement plutôt que de se tromper.

## 4. Glossaire rapide

- **CCRT** — Chill-Coma Recovery Time : temps de réveil après un choc froid.
- **Puits (well)** — petit récipient circulaire où est placée une drosophile.
- **Époque (epoch)** — un passage complet sur les données d'entraînement.
- **Surapprentissage** — le modèle mémorise l'entraînement et se dégrade sur des données neuves (visible : validation qui remonte).
- **Arrêt précoce** — on garde le meilleur point mesuré sur la validation, pas la dernière époque.
- **MAE (erreur moyenne)** — écart moyen entre le réveil prédit et le réveil annoté, en images. 1 image = 1 seconde.
- **±5 images** — le réveil est considéré réussi si l'estimation est à moins de 5 images du vrai réveil.
- **Abstention (`no_safe_candidate`)** — le modèle ne trouve pas de réglage assez sûr sur la validation : il ne confirme rien automatiquement. Ce n'est pas « tout le monde dort ».
- **Grad-CAM / carte de chaleur** — visualisation de la zone de l'image qui a motivé la décision du modèle.
- **Prétraitement v3 vs v4** — v3 : contraste + horizontalisation. v4 : en plus, isolement de la mouche sur fond blanc et recadrage serré (peut rogner une aile sur certains cas).
- **Fusion de modèles** — combiner les décisions de plusieurs modèles (vote pondéré) pour garder le meilleur de chacun.

## 5. Questions pièges et réponses courtes

- **« Pourquoi la précision d'images (94 %) ne suffit pas ? »** — Parce que 1 300 images d'un même individu se ressemblent : classer 94 % des images ne dit pas si le moment du réveil est bon. L'indicateur utile est le ±5 images.
- **« C'est quoi exactement le critère de réussite ? »** — (à l'oral) réveil retrouvé à ±5 images pour au moins 95 % des individus, tous à ±8 images.
- **« Pourquoi deux grilles de test différentes ? »** — Les runs 1-2 viennent d'un jeu historique (60 réveils), les runs 3-4 d'une grille plus récente (53 réveils). On compare des tendances.
- **« Le Temporal-CNN voit combien de temps ? »** — 5 images, donc 5 secondes à 1 image/s.
- **« Ça tourne sur quel PC ? »** — L'application tourne sur PC classique (CPU), l'entraînement demande un GPU (RTX ~12 Go prévue au labo).
- **« Quand est-ce que je pourrai l'utiliser ? »** — Un export `.exe` sera partagé sous peu ; l'inférence sur le reste des données est en cours.
- **« Et le comptage des œufs ? »** — Tâche suivante, le format expérimental reste à définir avec l'équipe.
