"""Génère une page braille synthétique (points en relief ombrés) à partir d'un texte."""
import cv2
import numpy as np
from src.translate import encode_text
from src.alphabets import encode as _enc_lang


def _enc(t, lang):
    return _enc_lang(t, lang)



def render_braille(text_lines, d=14, margin=60, seed=0):
    rng = np.random.default_rng(seed)
    p, line_pitch = 2.4 * d, 4.2 * d
    ncols = max(len(encode_text(t)) for t in text_lines)
    W = int(2 * margin + ncols * p + d)
    H = int(2 * margin + len(text_lines) * line_pitch)
    img = np.full((H, W), 215, np.float32)
    r = 0.32 * d
    for li, t in enumerate(text_lines):
        for ci, cell in enumerate(encode_text(t)):
            for ch in cell:
                n = int(ch) - 1
                col, row = n // 3, n % 3
                cx = margin + ci * p + col * d + rng.normal(0, 0.4)
                cy = margin + li * line_pitch + row * d + rng.normal(0, 0.4)
                # relief : reflet en haut-gauche, ombre en bas-droite
                cv2.circle(img, (int(round(cx + 0.25 * r)), int(round(cy + 0.25 * r))),
                           int(r), 150, -1, cv2.LINE_AA)
                cv2.circle(img, (int(round(cx - 0.2 * r)), int(round(cy - 0.2 * r))),
                           int(0.7 * r), 245, -1, cv2.LINE_AA)
    img += rng.normal(0, 2, img.shape)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def render_digital(text_lines, d=11, margin=30, filled=(168, 95, 42), seed=0, lang="fr"):
    """Braille "dessiné" : points pleins (bleu) et cercles vides, comme dans les tableaux."""
    p, line_pitch = 2.4 * d, 4.4 * d
    ncols = max(len(_enc(t, lang)) for t in text_lines)
    W = int(2 * margin + ncols * p + d)
    H = int(2 * margin + len(text_lines) * line_pitch)
    img = np.full((H, W, 3), 255, np.uint8)
    r = int(0.42 * d)
    for li, t in enumerate(text_lines):
        for ci, cell in enumerate(_enc(t, lang)):
            for n in range(6):
                col, row = n // 3, n % 3
                cx = int(margin + ci * p + col * d); cy = int(margin + li * line_pitch + row * d)
                if str(n + 1) in cell:
                    cv2.circle(img, (cx, cy), r, filled, -1, cv2.LINE_AA)
                else:
                    cv2.circle(img, (cx, cy), r, filled, 1, cv2.LINE_AA)
    return img
