"""Génère data/lighting_test/<condition>/imgXX.jpg + imgXX.txt (texte attendu)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2
from tests.synth import render_braille
from eval.lighting import apply_lighting, MODES

TEXTS = [
    ["bonjour le monde", "le braille se lit avec les doigts"],
    ["Paris est la capitale de la France", "vive les memoires reussis"],
    ["a l'ecole les eleves apprennent", "chaque jour est une chance"],
    ["la lumiere change la lecture", "les points sont en relief"],
    ["Madagascar est une grande ile", "Antananarivo est sa capitale"],
    ["le chat dort sur le canape", "il fait beau aujourd'hui"],
    ["lire c'est voyager", "le savoir se partage"],
    ["merci pour votre aide", "bonne journee a tous"],
    ["les etudiants preparent leur memoire", "avec patience et courage"],
    ["la technologie aide les aveugles", "chacun peut apprendre"],
]
root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "lighting_test")
for mode in MODES:
    os.makedirs(os.path.join(root, mode), exist_ok=True)
    for i, lines in enumerate(TEXTS):
        img = apply_lighting(render_braille(lines, seed=i), mode, seed=i)
        base = os.path.join(root, mode, f"img{i:02d}")
        cv2.imwrite(base + ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(base + ".txt", "w", encoding="utf-8").write("\n".join(lines))
print("ok")
