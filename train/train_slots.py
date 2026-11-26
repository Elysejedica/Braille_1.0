"""Classifieur "point présent ?" par emplacement. Ajoute la clé 'slots' au modèle.
python -m train.train_slots /chemin/braille_segment_character_natural"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, joblib
from sklearn.neural_network import MLPClassifier
from train.train_sk import load_split, augment, rng
from src.learned import cell_slot_feats, pad_xy, YC0

N_AUG = int(os.environ.get("N_AUG", 4))


def build_slots(data, n_aug):
    X, Y = [], []
    for g0, b0 in data:
        for k in range(n_aug + 1):
            g, boxes = (g0, b0) if k == 0 else augment(g0, b0)
            gq = pad_xy(g)
            for x, l in boxes:
                for _ in range(2):
                    xj = x + rng.normal(0, 2.0)          # erreur de position du détecteur
                    X.append(cell_slot_feats(gq, xj, YC0))
                    Y += [int(str(i + 1) in l) for i in range(6)]
    return np.concatenate(X), np.array(Y)


if __name__ == "__main__":
    root = sys.argv[1]
    t0 = time.time()
    train = load_split(root, "train")
    if os.path.exists("/tmp/slot_feats.npz"):
        z = np.load("/tmp/slot_feats.npz"); X, Y = z["X"], z["Y"]
    else:
        X, Y = build_slots(train, N_AUG)
        np.savez("/tmp/slot_feats.npz", X=X, Y=Y)
    print("patches:", X.shape, "part de points allumés:", Y.mean().round(2), f"{time.time()-t0:.0f}s", flush=True)
    clf = MLPClassifier((128, 64), alpha=1e-3, max_iter=25, early_stopping=True,
                        random_state=0).fit(X, Y)
    print(f"entraîné {time.time()-t0:.0f}s, val-interne {clf.best_validation_score_:.3f}", flush=True)
    m = joblib.load("models/braille_sk.joblib")
    m["slots"] = clf
    joblib.dump(m, "models/braille_sk.joblib", compress=3)
    print("sauvé")
