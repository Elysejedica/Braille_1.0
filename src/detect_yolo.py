"""Lecteur YOLO : détecte les cellules braille (63 classes = motifs de points), puis
regroupe en lignes, insère les espaces, et retourne des listes de cellules ("125", "", ...).
Fonctionne sur une ligne recadrée comme sur une page entière (plusieurs lignes).

Poids : models/braille_yolo.pt (produits par le notebook colab/braille_yolo_train.ipynb)."""
import os
import numpy as np
from .translate import label_to_dots

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "braille_yolo.pt")


def weights_available(path=None):
    return os.path.exists(path or DEFAULT_WEIGHTS)


def n_spaces(gap, pitch):
    """Nombre d'espaces entre deux cellules voisines, d'après l'écart de leurs centres.
    Un espace peut être PLUS ÉTROIT qu'une cellule (ex. capture d'écran : +0,5 pas) ou une cellule vide entière."""
    r = gap / pitch if pitch > 0 else 1.0
    if r < 1.25:
        return 0
    if r < 1.75:
        return 1
    return max(1, int(round(r)) - 1)


def boxes_to_lines(dets):
    """dets : liste de (x0, y0, x1, y1, classe, confiance), classe 0..62.
    Retourne (lignes, positions) : lignes = [[cellule, ...], ...] avec '' pour les espaces ;
    positions = [[(cx, cy), ...]] pour les cellules non vides (même ordre)."""
    if not dets:
        return [], []
    d = np.array(dets, dtype=float)
    cx, cy = (d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2
    h = np.median(d[:, 3] - d[:, 1])
    order = np.argsort(cy)
    lines, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if cy[b] - np.mean(cy[cur]) > 0.6 * h:
            lines.append(cur); cur = []
        cur.append(b)
    lines.append(cur)
    out, pos = [], []
    for ln in lines:
        ln = sorted(ln, key=lambda i: cx[i])
        xs = cx[ln]
        diffs = np.diff(xs)
        pitch = float(np.median(diffs[diffs <= 1.3 * diffs.min()])) if len(diffs) else 0.0
        cells = [label_to_dots(int(d[ln[0], 4]) + 1)]
        for k in range(1, len(ln)):
            cells += [""] * (1 if n_spaces(diffs[k - 1], pitch) else 0)
            cells.append(label_to_dots(int(d[ln[k], 4]) + 1))
        out.append(cells)
        pos.append([(float(cx[i]), float(cy[i])) for i in ln])
    return out, pos


class YoloReader:
    def __init__(self, weights=None, conf=0.3, iou=0.5, imgsz=640):
        weights = weights or DEFAULT_WEIGHTS
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"Poids YOLO introuvables : {weights}. Entraîne le modèle avec "
                "colab/braille_yolo_train.ipynb puis copie best.pt vers models/braille_yolo.pt")
        from ultralytics import YOLO          # import tardif : l'app marche sans ultralytics
        self.model = YOLO(weights)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz

    def predict_boxes(self, img_bgr):
        r = self.model.predict(img_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               agnostic_nms=True, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        xyxy, cls, cf = b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()
        return [(*xyxy[i], int(cls[i]), float(cf[i])) for i in range(len(cls))]

    def read(self, img_bgr):
        """-> (lignes de cellules, positions, détections brutes)"""
        dets = self.predict_boxes(img_bgr)
        lines, pos = boxes_to_lines(dets)
        return lines, pos, dets
