"""Points pleins uniformes (clairs sur fond sombre ou sombres sur fond clair), sans cercles vides :
captures d'écran, braille numérique "dessiné" avec seulement les points allumés.
On teste les deux polarités et on garde celle qui donne des taches rondes de taille homogène ;
le cadre éventuel (grande tache) est ignoré."""
import cv2
import numpy as np


def find_solid_dots(img_bgr, min_dots=8):
    """-> tableau (N,2) des centres, ou None si l'image n'a pas ce style (photos de papier, etc.)."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = g.astype(np.float32)
    med = float(np.median(g))
    best = None
    for pol in (1, -1):
        dev = np.clip(pol * (g - med), 0, 255).astype(np.uint8)
        if dev.max() < 40:
            continue
        t, _ = cv2.threshold(dev, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = (dev > t).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if n < 2:
            continue
        areas = st[1:, cv2.CC_STAT_AREA].astype(float)
        small = areas[areas < 8 * np.median(areas)]
        if len(small) < min_dots:
            continue
        m = np.median(small)
        keep = []
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]; w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            if 0.5 * m <= a <= 2.0 * m and 0.7 < w / h < 1.4 and a / (w * h) > 0.55:
                keep.append(i)
        if len(keep) < min_dots:
            continue
        a_keep = st[keep, cv2.CC_STAT_AREA].astype(float)
        cv_area = a_keep.std() / a_keep.mean()
        if cv_area > 0.35:
            continue                                   # taches de tailles disparates : pas ce style
        score = len(keep) * (1 - cv_area)
        if best is None or score > best[0]:
            best = (score, np.array([cen[i] for i in keep]))
    return None if best is None else best[1]
