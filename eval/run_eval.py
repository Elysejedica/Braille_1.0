"""python -m eval.run_eval  -> CER moyen par condition d'éclairage et par méthode.
Pour les vraies photos : mets-les dans data/lighting_test/<condition>/photoXX.jpg + photoXX.txt (texte attendu).
Le texte attendu est comparé tel quel : choisis la langue avec LANG=fr|en|es|... (défaut fr)."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.preprocess import load_image
from src.pipeline import run_pipeline, MODEL_LEARNED
from src.detect_yolo import weights_available
from eval.metrics import cer, word_accuracy

root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lighting_test")
lang = os.environ.get("LANG_BRAILLE", "fr")
methods = [("classic", False), ("classic", True)]
if os.path.exists(MODEL_LEARNED): methods.append(("learned", False))
if weights_available(): methods.append(("yolo", False))
for method, clahe in methods:
    print(f"\n--- méthode={method}{' +CLAHE' if clahe else ''} ---")
    for cond in sorted(os.listdir(root)):
        c, w, t = [], [], []
        for jpg in sorted(glob.glob(os.path.join(root, cond, "*.jpg"))):
            ref = open(jpg[:-4] + ".txt", encoding="utf-8").read()
            out = run_pipeline(load_image(jpg), method=method, use_clahe=clahe, lang=lang)
            c.append(cer(ref, out["text"])); w.append(word_accuracy(ref, out["text"]))
            t.append(out["timing"]["total"])
        print(f"{cond:15s} CER={np.mean(c):.3f}  mots justes={np.mean(w):.2f}  {np.mean(t)*1000:.0f} ms  (n={len(c)})")
