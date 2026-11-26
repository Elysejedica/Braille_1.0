import os
import time
import cv2
from .preprocess import preprocess, resize_max
from .detect_classic import detect_classic
from .detect_digital import detect_digital, cells_to_lines
from .detect_points import find_solid_dots
from .grid import decode_line_seq
from .detect_classic import estimate_spacing, _group_lines
from .alphabets import decode, guess_language, NAMES
from . import langid
from .detect_yolo import weights_available

_LEARNED = None
_YOLO = None
MODEL_LEARNED = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "braille_sk.joblib")


def _learned():
    global _LEARNED
    if _LEARNED is None:
        from .learned import LearnedReader
        _LEARNED = LearnedReader()
    return _LEARNED


def _yolo():
    global _YOLO
    if _YOLO is None:
        from .detect_yolo import YoloReader
        _YOLO = YoloReader()
    return _YOLO


def resolve_lang(cell_lines, lang, candidates=None, fallback="fr"):
    """Retourne (langue, confiance, classement). lang='auto' : la langue est DEVINÉE à partir des cellules
    (src/langid.py). Sinon la langue demandée est utilisée telle quelle (confiance 1)."""
    if lang != "auto":
        return lang, 1.0, []
    flat = [c for line in cell_lines for c in line + [""]]
    if langid.AVAILABLE:
        return langid.detect(flat, candidates, fallback)
    g = guess_language(flat, candidates)                      # repli minimal si langdetect absent
    return (g[0][0], 0.0, []) if g and g[0][1] >= 2.0 else (fallback, 0.0, [])


def run_pipeline(img_bgr, method="auto", use_clahe=False, lang="auto", candidates=None):
    """Image BGR -> dict(text, lines, lang, mode, n_dots, timing, annotated).
    method : auto | points | yolo | learned | digital | classic.   lang : 'auto' (défaut : le programme trouve la langue) ou un code de src.alphabets.
    candidates : restreint la détection automatique à ces langues (ex. ['fr','en','es'])."""
    t0 = time.perf_counter()
    img = resize_max(img_bgr, 1600)
    annotated = img.copy()
    cell_lines, mode, n_dots = [], None, 0
    t1 = time.perf_counter()

    # 1) braille dessiné (points pleins / cercles vides)
    if method in ("auto", "digital"):
        dcells, _ = detect_digital(img)
        if dcells and (method == "digital" or len(dcells) >= 3):
            mode, cell_lines, n_dots = "digital", cells_to_lines(dcells), 6 * len(dcells)
            for c in dcells:
                x, y, d = int(c.center[0]), int(c.center[1]), int(c.d)
                cv2.rectangle(annotated, (x - d, y - int(1.5 * d)), (x + d, y + int(1.5 * d)), (0, 160, 0), 1)
    # 1b) points pleins uniformes (captures d'écran : points clairs sur fond sombre, etc.)
    if mode is None and method in ("auto", "points"):
        pts = find_solid_dots(img)
        if pts is not None:
            d = estimate_spacing(pts)
            mode, n_dots = "points", len(pts)
            cell_lines = [decode_line_seq(lp)[0] for lp in _group_lines(pts, d)]
            for x, y in pts:
                cv2.circle(annotated, (int(x), int(y)), 5, (0, 0, 255), 1)
    # 2) YOLO (si les poids entraînés sont présents)
    if mode is None and (method == "yolo" or (method == "auto" and weights_available())):
        lines, pos, dets = _yolo().read(img)
        mode, cell_lines, n_dots = "yolo", lines, sum(len(c) for l in lines for c in l)
        for x0, y0, x1, y1, *_ in dets:
            cv2.rectangle(annotated, (int(x0), int(y0)), (int(x1), int(y1)), (0, 160, 0), 1)
    # 3) lecteur scikit-learn (lignes recadrées de photos)
    if mode is None and (method == "learned" or (method == "auto" and os.path.exists(MODEL_LEARNED))):
        from .learned import insert_spaces
        cells, cx, _, _ = _learned().read_line(img)
        mode = "learned"
        cell_lines = [insert_spaces(cells, cx)] if cells else []
        n_dots = sum(len(c) for c in cells)
    # 4) baseline classique (relief sur papier, images propres)
    if mode is None and method in ("auto", "classic"):
        gray = preprocess(img, use_clahe=use_clahe)
        res = detect_classic(gray)
        mode, cell_lines, n_dots = "classic", [[c.dots for c in line] for line in res.lines], len(res.dots_xy)
        for x, y in res.dots_xy:
            cv2.circle(annotated, (int(x), int(y)), 4, (0, 0, 255), 1)
    if mode is None:
        raise ValueError(f"méthode inconnue : {method}")
    t2 = time.perf_counter()

    lang_used, lang_conf, ranking = resolve_lang(cell_lines, lang, candidates)
    line_texts = [decode(l, lang_used) for l in cell_lines] or [""]
    t3 = time.perf_counter()
    return {
        "mode": mode, "lang": lang_used, "lang_confidence": lang_conf, "lang_auto": lang == "auto",
        "lang_ranking": [(l, c, t) for l, c, t in ranking[:3]], "text": "\n".join(line_texts), "lines": line_texts,
        "cells": cell_lines, "n_dots": n_dots, "annotated": annotated,
        "timing": {"preprocess": t1 - t0, "detect": t2 - t1, "translate": t3 - t2, "total": t3 - t0},
    }
