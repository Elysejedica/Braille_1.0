"""Vérifie la lecture des tableaux de référence + du braille numérique synthétique."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2
from src.detect_digital import detect_digital, cells_to_lines
from src.translate import decode_cells, encode_text, dots_to_label, label_to_dots, BASE
from src.pipeline import run_pipeline
from eval.metrics import cer
from tests.synth import render_digital

UP = "/mnt/user-data/uploads/1794922335497_"

# encodage numérique (image "encoding")
assert [dots_to_label(x) for x in ("1", "12", "14", "123456")] == [1, 3, 9, 63]
assert all(dots_to_label(label_to_dots(i)) == i for i in range(1, 64))
print("OK encodage 1..63")

# tableau lettres + accents : 40 cellules
if os.path.exists(UP + "braille_accens.png"):
    cells, _ = detect_digital(cv2.imread(UP + "braille_accens.png"))
    rows = {}
    for c in cells: rows.setdefault(round(c.center[1] / 40), []).append(c)
    got = []
    for r in sorted(rows):
        cs = sorted(rows[r], key=lambda c: c.center[0])
        if len(cs) >= 5: got += [BASE.get(c.dots, "?") for c in cs]
    exp = list("abcdefghijklmnopqrstuvxyzçéàèùâêîôûëïüœw")
    print("tableau accents :", sum(a == b for a, b in zip(got, exp)), "/", len(exp))

    # tableau ponctuation / chiffres + exemples
    cells, _ = detect_digital(cv2.imread(UP + "braille_nombre.png"))
    lines = cells_to_lines(cells)
    for l in lines: print(repr(decode_cells(l)))
    ex = [l for l in lines if "46" in l[:1]]
    print("exemple lu :", repr(decode_cells(ex[0])) if ex else "non trouvé", "(attendu 'Braille 1901')")

# braille numérique synthétique, y compris majuscules, chiffres, ponctuation, accents
T = ["Bonjour le monde", "Paris 1901 est belle", "ecole : l'eleve arrive !", "ete cafe 2026"]
img = render_digital(T)
out = run_pipeline(img, lang="fr")
print("mode:", out["mode"])
for a, b in zip(T, out["lines"]): print(repr(a), "->", repr(b))
print("CER =", round(cer("\n".join(T), out["text"]), 3))
