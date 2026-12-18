#!/usr/bin/env python3
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(BASE, "assets")
LOGO_ISTIC = os.path.join(A, "ISTIC.png")
LOGO_UR = os.path.join(A, "UnivRennes.png")
LOGO_ECO = os.path.join(A, "Ecobio.png")
MONTAGE = os.path.join(A, "montage_run4.png")
WING_RAW = os.path.join(A, "wing_raw.png")
WING_FINAL = os.path.join(A, "wing_final.png")
GC1_IN = os.path.join(A, "gc1_input.png")
GC1_HM = os.path.join(A, "gc1_heatmap.png")
GC2_IN = os.path.join(A, "gc2_input.png")
GC2_HM = os.path.join(A, "gc2_heatmap.png")
LOSS_TRAIN = os.path.join(A, "run4_loss_train_top3.png")
LOSS_VAL = os.path.join(A, "run4_loss_validation_top3.png")

DARK = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x44, 0x44, 0x44)
ACCENT = RGBColor(0x0E, 0x7C, 0x86)
RED = RGBColor(0xB0, 0x30, 0x30)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def title_bar(s, text):
    box = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = DARK


def bullets(s, items, left=0.7, top=1.4, width=12.0, height=5.6, size=18, space_after=10):
    height = min(height, 7.4 - top)
    box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        text, level = (item if isinstance(item, tuple) else (item, 0))
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        r = p.add_run()
        r.text = ("• " if level == 0 else "– ") + text
        r.font.size = Pt(size if level == 0 else size - 2)
        r.font.color.rgb = GREY
        p.space_after = Pt(space_after)
    return box


def caption(s, text, left, top, width, size=12, bold=False, color=GREY):
    box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(min(0.9, 7.4 - top)))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def pic(s, path, left, top, width=None, height=None):
    return s.shapes.add_picture(path, Inches(left), Inches(top),
                                Inches(width) if width else None,
                                Inches(height) if height else None)


def add_table(s, data, left, top, width, height, col_widths=None, font=12, header_font=12):
    rows, cols = len(data), len(data[0])
    gfx = s.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = gfx.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(header_font if ri == 0 else font)
                    r.font.bold = ri == 0
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if ri == 0 else GREY
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = DARK
    return tbl


# --- Slide 1 : titre ---
s = slide()
box = s.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(2.2))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run()
r.text = "FlyScope"
r.font.size = Pt(54)
r.font.bold = True
r.font.color.rgb = DARK
p2 = tf.add_paragraph()
r = p2.add_run()
r.text = "Mesure automatique du CCRT (temps de réveil) de la drosophile"
r.font.size = Pt(26)
r.font.color.rgb = ACCENT
p3 = tf.add_paragraph()
r = p3.add_run()
r.text = "Stage ECOBIO / ISTIC"
r.font.size = Pt(18)
r.font.color.rgb = GREY
pic(s, LOGO_ISTIC, 1.0, 4.6, width=3.2)
pic(s, LOGO_UR, 5.0, 4.6, width=3.4)
pic(s, LOGO_ECO, 9.2, 4.6, width=3.0)

# --- Slide 2 : problème ---
s = slide()
title_bar(s, "Le problème du quotidien")
bullets(s, [
    "Le CCRT = temps que met une drosophile à se réveiller après un choc froid.",
    "Aujourd'hui, mesuré à la main, individu par individu.",
    "Objectif : que l'ordinateur estime automatiquement le moment du réveil de chaque individu.",
    "Un réveil mal placé de quelques images = plusieurs secondes d'erreur sur le CCRT.",
], top=1.7, size=20, space_after=26)

# --- Slide 3 : application ---
s = slide()
title_bar(s, "L'application FlyScope")
bullets(s, [
    "Logiciel local : les images restent sur le PC, rien n'est envoyé sur Internet.",
    "On charge une séquence, on annote Coma / Awake, on corrige les prédictions du modèle, on exporte les CCRT.",
    "Un export .exe autonome sera partagé sous peu.",
], top=1.7, size=20, space_after=26)

# --- Slide 4 : données ---
s = slide()
title_bar(s, "Les données")
bullets(s, [
    "Grille de puits filmée par le dessus, 1 image par seconde.",
    "Grille de test : 61 individus, 53 réveils observés.",
    "Règle d'or : les individus servant à valider les modèles sont toujours différents de ceux utilisés pour l'entraînement.",
    "Prétraitement identique en entraînement et en inférence : fond nettoyé, mouche isolée, contraste, orientation horizontale.",
], top=1.7, size=20, space_after=22)

# --- Slide 5 : modèles ---
s = slide()
title_bar(s, "Les 6 modèles testés")
data = [
    ["Modèle", "Ce que c'est (architecture)", "Comment il décide"],
    ["ResNet-18 / ResNet-50",
     "Réseau de neurones à convolutions (CNN) qui classe chaque image seule. ResNet-50 = version plus profonde (50 couches) que ResNet-18 (18 couches).",
     "Vote sur l'apparence de la mouche dans le puits."],
    ["DinoV2 + forêt",
     "DinoV2 : grand modèle de vision (transformer) pré-entraîné en auto-apprentissage sur des millions d'images ; on en extrait une description riche de chaque image.",
     "Une forêt aléatoire lit cette description et décide Coma / Awake."],
    ["DeepEthogram",
     "Pipeline en 3 étapes : (1) flot optique = mouvement entre images, (2) classification apparence + mouvement, (3) module temporel qui lisse les décisions dans le temps.",
     "Décision combinant image et mouvement, lissée dans le temps."],
    ["Temporal-CNN",
     "CNN 3D : lit d'un coup un petit clip de plusieurs images consécutives.",
     "Décision fondée sur le mouvement réel de la mouche."],
    ["SLEAP + forêt",
     "SLEAP estime la posture (points anatomiques : tête, thorax, pattes) ; une forêt aléatoire exploite les distances entre ces points.",
     "Décision basée sur la forme et la position du corps."],
]
add_table(s, data, 0.5, 1.35, 12.3, 5.6, col_widths=[2.3, 6.6, 3.4], font=11.5, header_font=13)

# --- Slide 6 : prétraitement ---
s = slide()
title_bar(s, "Le prétraitement : de la photo brute à l'entrée du modèle")
pic(s, MONTAGE, 0.4, 1.3, height=5.3)
caption(s, "Pipeline complet (15 étapes) : puits brut, mouche isolée sur fond blanc, contraste, horizontal, recadrage serré.", 0.4, 6.75, 5.2, size=11)
pic(s, WING_RAW, 6.2, 1.5, height=2.2)
pic(s, WING_FINAL, 8.7, 1.5, height=2.2)
caption(s, "Cas limite : sur certains échantillons, le recadrage serré rogne légèrement une aile.", 6.2, 3.9, 6.6, size=13, bold=True)
caption(s, "À gauche : image brute du puits. À droite : image finale donnée au modèle.", 6.2, 5.2, 6.6, size=12)

# --- Slide 7 : résultats run 3 / run 4 ---
s = slide()
title_bar(s, "Résultats : run 3 vs run 4 (mêmes données de test, 53 réveils)")
data = [
    ["Modèle", "Réveils détectés (run 4)", "À ±5 images (run 3 puis run 4)", "À ±10 images (run 3 puis run 4)", "Erreur moyenne (run 4)"],
    ["DinoV2-RF (nouveau)", "53/53 (100 %)", "nouveau, 66,0 %", "nouveau, 67,9 %", "50 images"],
    ["DeepEthogram", "50/53 (94,3 %)", "67,9 % puis 60,4 %", "73,6 % puis 64,2 %", "24 images"],
    ["ResNet-50", "50/53 (94,3 %)", "66,0 % puis 58,5 %", "67,9 % puis 62,3 %", "40 images"],
    ["ResNet-18", "49/53 (92,5 %)", "54,7 % puis 50,9 %", "56,6 % puis 58,5 %", "27 images"],
    ["Temporal-CNN", "36/53 (67,9 %)", "30,2 % puis 39,6 %", "37,7 % puis 45,3 %", "37 images"],
    ["SLEAP-RF", "abstention prudente", "n/a", "n/a", "n/a"],
]
add_table(s, data, 0.5, 1.35, 12.3, 3.9, col_widths=[2.7, 2.5, 2.7, 2.7, 1.7], font=13, header_font=11.5)
bullets(s, [
    "La détection progresse (DinoV2-RF détecte tous les réveils), mais la précision temporelle reste insuffisante pour l'instant.",
], top=5.5, size=16)

# --- Slide 8 : évolution runs 1 à 4 ---
s = slide()
title_bar(s, "Évolution sur toute la durée du stage (ResNet-18, présent à chaque run)")
data = [
    ["Run", "Prétraitement", "Réveils à ±5 images", "À ±8 images", "Erreur moyenne"],
    ["1 (début)", "Origine : image 200x200 en niveaux de gris, seuillage Otsu", "12/60", "12/60", "286 images"],
    ["2", "Prétraitement et réglages améliorés", "29/60", "31/60", "86 images"],
    ["3", "v3 : contraste + mise à l'horizontale", "29/53", "non exporté (±10 : 30/53)", "52 images"],
    ["4 (actuel)", "v4 : mouche isolée sur fond blanc + recadrage serré", "27/53", "31/53", "27 images"],
]
add_table(s, data, 0.5, 1.35, 12.3, 3.2, col_widths=[1.5, 4.6, 2.0, 2.4, 1.8], font=12.5, header_font=12)
bullets(s, [
    "L'erreur moyenne est divisée par environ 10 entre le run 1 et le run 4 : le prétraitement a été déterminant.",
    "Le prétraitement v4 divise encore par 2 l'erreur du run 3 (52 puis 27 images).",
    "Attention : runs 1-2 et runs 3-4 utilisent des grilles de test différentes (60 puis 53 réveils) : on compare des tendances, pas des valeurs exactes.",
], top=4.9, size=14, space_after=12)

# --- Slide 9 : courbes ---
s = slide()
title_bar(s, "Les courbes d'entraînement (run 4, 3 premiers modèles)")
pic(s, LOSS_TRAIN, 0.7, 1.35, height=5.5)
pic(s, LOSS_VAL, 4.1, 1.35, height=5.5)
caption(s, "entraînement", 0.7, 6.95, 3.0, size=13, bold=True)
caption(s, "validation", 4.1, 6.95, 3.0, size=13, bold=True)
bullets(s, [
    "Perte d'entraînement (à gauche) : toutes les courbes convergent bien.",
    "Perte de validation (à droite) : elle remonte après l'époque 3 sur ResNet, signe de surapprentissage.",
    "On garde donc la meilleure époque mesurée sur la validation (arrêt précoce), pas la dernière.",
], left=7.6, top=1.8, width=5.3, size=17, space_after=22)

# --- Slide 10 : Grad-CAM ---
s = slide()
title_bar(s, "Où le modèle regarde, et son instabilité image par image")
pic(s, GC1_IN, 0.5, 1.6, height=1.7)
pic(s, GC1_HM, 2.7, 1.6, height=1.7)
caption(s, "Deux frames très proches dans le temps, vues par le Temporal-CNN. Celle-ci prédit « coma » 0,71 : correct (vérité = coma). La chaleur se concentre sur le corps.", 0.5, 3.5, 6.2, size=12, bold=True)
pic(s, GC2_IN, 7.1, 1.6, height=1.7)
pic(s, GC2_HM, 9.4, 1.6, height=1.7)
caption(s, "Celle-ci, quasi identique, prédit « awake » 0,68 : erreur, la mouche est toujours en coma.", 7.1, 3.5, 5.7, size=12, bold=True)
bullets(s, [
    "Même un modèle temporel peut basculer d'une image à l'autre sur des changements imperceptibles : la stabilité image par image n'est pas encore acquise.",
], top=4.6, size=16)

# --- Slide 11 : marche / coince ---
s = slide()
title_bar(s, "Ce qui marche / ce qui coince")
box = s.shapes.add_textbox(Inches(0.7), Inches(1.6), Inches(5.9), Inches(5.4))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Ce qui marche"
r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = ACCENT
for t in [
    "Détection des réveils jusqu'à 100 % (DinoV2-RF).",
    "Précision brute d'environ 94 % d'images bien classées.",
    "Prétraitement robuste : fond nettoyé, mouche bien cadrée et horizontale.",
]:
    p = tf.add_paragraph(); r = p.add_run(); r.text = "• " + t
    r.font.size = Pt(18); r.font.color.rgb = GREY; p.space_after = Pt(18)
box = s.shapes.add_textbox(Inches(6.9), Inches(1.6), Inches(5.9), Inches(5.4))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Ce qui coince"
r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = RED
for t in [
    "Précision temporelle : environ 66 % à ±5 images et 68 % à ±10 images au mieux (run 4).",
    "Les réveils sont souvent annoncés trop tôt.",
    "La décision peut basculer sur des changements d'image imperceptibles.",
    "Cas limites du prétraitement (aile légèrement rognée).",
]:
    p = tf.add_paragraph(); r = p.add_run(); r.text = "• " + t
    r.font.size = Pt(18); r.font.color.rgb = GREY; p.space_after = Pt(14)

# --- Slide 12 : pistes ---
s = slide()
title_bar(s, "Prochaines pistes")
bullets(s, [
    "Inférence et évaluation sur le reste des données (grilles jamais vues), en cours.",
    "Export .exe pour les utilisateurs, sous peu.",
    "Fusion des modèles : combiner DinoV2-RF (excellent en détection) avec DeepEthogram / ResNet (meilleurs en précision temporelle), par vote pondéré ou combinaison des scores. Piste la plus prometteuse à court terme, à valider proprement.",
    "Comptage des œufs : tâche suivante.",
], top=1.7, size=18, space_after=24)

# --- Slide 13 : merci ---
s = slide()
box = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.5))
tf = box.text_frame
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Merci"
r.font.size = Pt(48); r.font.bold = True; r.font.color.rgb = DARK
pic(s, LOGO_ISTIC, 1.0, 4.4, width=3.0)
pic(s, LOGO_UR, 5.0, 4.4, width=3.2)
pic(s, LOGO_ECO, 9.0, 4.4, width=2.8)

total = len(prs.slides._sldIdLst)
for idx, sl in enumerate(prs.slides, 1):
    if idx == 1:
        continue
    box = sl.shapes.add_textbox(Inches(12.35), Inches(7.05), Inches(0.85), Inches(0.35))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = f"{idx} / {total}"
    r.font.size = Pt(11)
    r.font.color.rgb = GREY

prs.save(os.path.join(BASE, "presentation_CCRT_FlyScope.pptx"))
print("OK", len(prs.slides._sldIdLst), "slides ->", os.path.join(BASE, "presentation_CCRT_FlyScope.pptx"))
