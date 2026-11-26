"""Texte -> image braille synthétique -> éclairage -> pipeline -> CER par condition."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from tests.synth import render_braille
from eval.lighting import apply_lighting, MODES
from eval.metrics import cer
from src.pipeline import run_pipeline
from src.translate import decode_cells, encode_text

TEXTS = [
    "bonjour le monde",
    "le braille se lit avec les doigts",
    "Paris est la capitale de la France",
    "vive les memoires reussis en 2026",
    "a l'ecole les eleves apprennent",
]

# 1) la traduction seule doit être parfaite (aller-retour)
for t in TEXTS:
    assert decode_cells(encode_text(t)) == t, t
print("OK traduction aller-retour")

# 2) pipeline complet par condition d'éclairage
for clahe in (False, True):
    print(f"\n--- CLAHE={clahe} ---")
    for mode in MODES:
        errs = []
        for i in range(3):
            img = render_braille(TEXTS, seed=i)
            img = apply_lighting(img, mode, seed=i)
            out = run_pipeline(img, method="classic", use_clahe=clahe)
            errs.append(cer("\n".join(TEXTS), out["text"]))
        print(f"{mode:10s} CER moyen = {np.mean(errs):.3f}")
