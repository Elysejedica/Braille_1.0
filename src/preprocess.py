import cv2
import numpy as np


def load_image(path, max_side=1600):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return resize_max(img, max_side)


def resize_max(img, max_side=1600):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img_bgr, use_clahe=False, denoise=True):
    """Retourne une image en niveaux de gris. Chaque option est activable
    pour permettre une étude d'ablation dans le mémoire."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if denoise:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray
