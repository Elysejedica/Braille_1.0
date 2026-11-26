"""Contrôle sur TES images de référence (dossier samples/). Lance : python -m tests.test_samples
Si ce test échoue chez toi alors qu'il passe ici, tu n'utilises pas la dernière version ou une dépendance manque."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from src.pipeline import run_pipeline
from src.detect_digital import detect_digital
from src.alphabets import NAMES
from src.translate import BASE

S = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("OK   " if ok else "ECHEC"), name, detail)


# 1) capture d'écran : points blancs sur fond sombre, SANS indiquer ni méthode ni langue
o = run_pipeline(cv2.imread(f"{S}/jedica.png"))
check("jedica.png -> texte", o["text"].strip() == "Bonjour, je suis Jedica", repr(o["text"]))
check("jedica.png -> langue détectée", o["lang"] == "fr", f"{NAMES[o['lang']]} {o['lang_confidence']:.0%} (mode {o['mode']})")

# 2) tableau lettres + accents : 40 cellules attendues dans l'ordre
cells, _ = detect_digital(cv2.imread(f"{S}/tableau_accents.png"))
rows = {}
for c in cells: rows.setdefault(round(c.center[1] / 40), []).append(c)
got = "".join(BASE.get(c.dots, "?") for r in sorted(rows) if len(rows[r]) >= 5
              for c in sorted(rows[r], key=lambda c: c.center[0]))
check("tableau_accents.png", got == "abcdefghijklmnopqrstuvxyzçéàèùâêîôûëïüœw", got)

# 3) ponctuation + chiffres
o = run_pipeline(cv2.imread(f"{S}/tableau_ponctuation_chiffres.png"), lang="fr")
check("tableau_ponctuation_chiffres.png", "1 2 3 4 5 6 7 8 9 0" in o["text"] and ",  ;  :  .  ?  !" in o["text"].replace("'", "'"),
      repr(o["text"][:60]))
print("\nTOUT BON" if not fails else f"\n{fails} échec(s)")
sys.exit(1 if fails else 0)
