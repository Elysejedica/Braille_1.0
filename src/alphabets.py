"""Alphabets braille multilingues : cellule (points) -> caractère, selon la langue.

Une même cellule n'a PAS le même sens partout (ex. 12356 = à en français/italien, á en espagnol/portugais).
La lecture des 6 points est donc indépendante de la langue ; seule la traduction change.

Sources :
 - fr : tableaux fournis (src/translate.py) ; en : dataset Natural Braille (src/translate.py)
 - autres : tables liblouis, extraites par tools/build_tables.py -> src/braille_tables.json
   (grade 1 / non abrégé ; le braille abrégé n'est PAS géré).
"""
import json, os, re
from .translate import decode_cells as _decode_fr_en, BASE, _CFG

_PATH = os.path.join(os.path.dirname(__file__), "braille_tables.json")
_T = json.load(open(_PATH, encoding="utf-8")) if os.path.exists(_PATH) else {}
UNKNOWN = "\ufffd"
DEFAULT_NUM = "3456"                 # signe numérique international
_AJ = ["1", "12", "14", "145", "15", "124", "1245", "125", "24", "245"]   # a..j -> 1..0
DEFAULT_DIGITS = dict(zip(_AJ, "1234567890"))

NAMES = {"fr": "Français", "en": "English"}
NAMES.update({k: v["name"] for k, v in _T.items()})


def languages():
    """Codes de langue disponibles."""
    return sorted(NAMES)


def decode(cells, lang="fr"):
    """Liste de cellules (str de points, '' = espace) -> texte dans la langue `lang`."""
    if lang in ("fr", "en"):
        return _decode_fr_en(cells, lang)
    t = _T[lang]
    base, cap = t["cells"], t["capital"]
    num = t["number"] or DEFAULT_NUM
    digits = t["digits"] or DEFAULT_DIGITS
    out, caps, in_num = [], False, False
    for c in cells:
        if c == "":
            out.append(" "); caps = in_num = False
        elif cap and c == cap and c not in base:
            caps = True
        elif c == num and c not in base:
            in_num = True
        elif in_num and c in digits:
            out.append(digits[c])
        else:
            in_num = False
            ch = base.get(c, UNKNOWN)
            if caps and ch != UNKNOWN:
                ch = ch.upper(); caps = False
            out.append(ch)
    return "".join(out)


def encode(text, lang="fr"):
    """Texte -> cellules (pour tests / génération d'images)."""
    if lang == "fr":
        from .translate import encode_text
        return encode_text(text)
    if lang == "en":
        base, cap, num, digits = _CFG["en"]["base"], "6", "3456", _CFG["en"]["digits"]
    else:
        t = _T[lang]
        base, cap, num, digits = t["cells"], t["capital"], t["number"] or DEFAULT_NUM, t["digits"] or DEFAULT_DIGITS
    rev = {v: k for k, v in base.items()}
    rev_d = {v: k for k, v in digits.items()}
    alias = {"\u00bf": "?", "\u00a1": "!", "\u00ab": '"', "\u00bb": '"'}
    out, in_num = [], False
    for ch in text:
        ch = alias.get(ch, ch) if ch not in rev else ch
        if ch == " ":
            out.append(""); in_num = False
        elif ch in rev_d and ch.isdigit():
            if not in_num: out.append(num); in_num = True
            out.append(rev_d[ch])
        else:
            in_num = False
            if ch != ch.lower():
                if cap: out.append(cap)
                ch = ch.lower()
            if ch in rev: out.append(rev[ch])
    return out


# --- devinette de la langue (heuristique, fiable seulement sur du texte assez long) ---
STOP = {
    "fr": "le la les de des du un une et est en que qui dans pour pas sur au avec ce il elle nous vous",
    "en": "the and of to in is that it was for on are with as his they be at one have this from",
    "es": "el la los las de que y en un una es por con para no se su al lo como mas pero sus",
    "pt": "o a os as de que e em um uma para com nao se por mais como mas foi ao dos das",
    "de": "der die das und ist nicht ein eine zu den mit von auf ich sie es dem auch sich im",
    "it": "il la le di che e un una per con non sono del della in da si ha come ma lo gli",
    "nl": "de het een en van is dat niet op te zijn met voor ze aan er maar om ook als bij",
    "sv": "och i att det som en p\u00e5 \u00e4r av f\u00f6r med till inte den har de",
    "ca": "el la els les de que i en un una per amb no es del al com s\u00f3n",
    "ro": "\u015fi \u0219i de la in un o cu pe nu este care sau din mai ca ce dar",
    "pl": "i w nie na z to \u017ce si\u0119 do jest ale jak po co tak za od",
    "cs": "a se na je \u017ee to s v o do ale jak by byl pro",
    "hu": "a az \u00e9s hogy nem is egy van meg de mint volt ez",
    "tr": "ve bir bu da de i\u00e7in ile ne daha \u00e7ok gibi var",
    "ru": "\u0438 \u0432 \u043d\u0435 \u043d\u0430 \u044f \u0447\u0442\u043e \u044d\u0442\u043e \u0441 \u043a\u0430\u043a \u043e\u043d \u0430 \u0442\u043e \u0432\u0441\u0435 \u043e\u043d\u0430 \u0442\u0430\u043a",
    "el": "\u03ba\u03b1\u03b9 \u03c4\u03bf \u03c4\u03b7 \u03c4\u03bf\u03c5 \u03bd\u03b1 \u03c3\u03b5 \u03ae \u03b5\u03af\u03bd\u03b1\u03b9 \u03c4\u03b7\u03bd \u03bc\u03b5",
}
_SW = {k: set(v.split()) for k, v in STOP.items()}


def guess_language(cells, candidates=None):
    """Classement [(langue, score), ...] : mots courants reconnus + part de cellules connues.
    Heuristique : sur 1-2 mots le résultat est ambigu ; fournissez `lang` si vous le connaissez."""
    res = []
    for lang in (candidates or [l for l in languages() if l in _SW]):
        txt = decode(cells, lang)
        words = re.findall(r"\w+", txt.lower())
        hits = sum(w in _SW.get(lang, ()) for w in words)
        known = 1 - txt.count(UNKNOWN) / max(1, len(txt))
        res.append((lang, hits + known))
    return sorted(res, key=lambda x: -x[1])
