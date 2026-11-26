"""Simulation d'éclairages (pour l'AUGMENTATION et des tests rapides).
Ne remplace PAS de vraies photos sous vraies lumières pour l'évaluation finale."""
import cv2
import numpy as np


def apply_lighting(img, mode, seed=0):
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if mode == "uniform":
        pass
    elif mode == "gradient":                      # lumière latérale
        f *= (0.45 + 0.75 * xx / w)[..., None]
    elif mode == "low_light":                     # peu de lumière + bruit
        f = 255 * (f / 255) ** 1.6 * 0.45
        f += rng.normal(0, 6, f.shape)
    elif mode == "flash":                         # point chaud + saturation
        r2 = ((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / (0.35 * max(h, w)) ** 2
        f = f * (0.7 + 1.1 * np.exp(-r2))[..., None] + 25
    elif mode == "shadow":                        # ombre portée partielle
        mask = (xx + 0.5 * yy) > 0.9 * w
        f[mask] *= 0.4
        f = cv2.GaussianBlur(f, (0, 0), 3) * 0 + f
    else:
        raise ValueError(mode)
    return np.clip(f, 0, 255).astype(np.uint8)


MODES = ["uniform", "gradient", "low_light", "flash", "shadow"]
