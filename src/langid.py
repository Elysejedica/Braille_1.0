"""Identification AUTOMATIQUE de la langue d'un texte braille, à partir des cellules seules.

Principe : la langue n'est pas connue. Pour CHAQUE langue candidate L :
  1. on décode les cellules avec l'alphabet de L ;
  2. on évalue si le texte obtenu est plausible en L, avec deux signaux complémentaires :
     - vraisemblance des lettres / groupes de 2-3 lettres (profils `langdetect`, plancher borné) ;
     - reconnaissance « ce texte est bien du L » (`langdetect`) ; elle seule serait trompée par l'écriture
       (du braille latin décodé en hindi donne du devanagari reconnu « hindi » avec certitude).
Un mauvais alphabet donne des accents absurdes, des cellules inconnues (�) ou un texte qui ressemble à une autre langue.
La meilleure langue est retenue, puis le programme décode UNIQUEMENT dans cette langue.

Poids (W_SELF) et température (TEMP) réglés sur mes phrases de test (tests/test_langid.py) : à re-vérifier
sur tes propres textes. Limite honnête : sur 1-2 mots plusieurs langues donnent le même texte ; la confiance est alors
faible et on renvoie la liste des langues restées plausibles.
"""
import json, math, os
from .alphabets import decode, languages, UNKNOWN

try:
    import langdetect
    from langdetect.utils.ngram import NGram
    _DIR = os.path.join(os.path.dirname(langdetect.__file__), "profiles")
    AVAILABLE = True
except Exception:                      # pragma: no cover
    AVAILABLE = False

FLOOR = 0.1            # un groupe de lettres absent du profil vaut 0,1 x le plus rare des groupes listés
W_SELF = 8.0           # poids de la reconnaissance « ce texte est bien du L »
TEMP = 24.0            # température de calibration de la confiance
_RAW, _FACTORY = {}, None


def _profile(lang):
    if lang not in _RAW:
        path = os.path.join(_DIR, lang)
        if not os.path.exists(path):
            _RAW[lang] = None
        else:
            p = json.load(open(path, encoding="utf-8"))
            nw = p["n_words"]
            p["pmin"] = [min(v for k, v in p["freq"].items() if len(k) == n) / nw[n - 1] for n in (1, 2, 3)]
            _RAW[lang] = p
    return _RAW[lang]


def _factory():
    global _FACTORY
    if _FACTORY is None:
        from langdetect import DetectorFactory, detector_factory
        DetectorFactory.seed = 0                       # résultats reproductibles
        detector_factory.init_factory()
        _FACTORY = detector_factory._factory
    return _FACTORY


def has_profile(lang):
    return AVAILABLE and _profile(lang) is not None


def loglik(text, lang):
    """Somme des log-probabilités des n-grammes (1-3 lettres), plancher borné pour les groupes absents."""
    p = _profile(lang)
    freq, nw, pmin = p["freq"], p["n_words"], p["pmin"]
    ng, tot = NGram(), 0.0
    ng.add_char(" ")
    for ch in text:
        ng.add_char(ch)
        for n in (1, 2, 3):
            g = ng.get(n)
            if g:
                tot += math.log(max(freq.get(g, 0) / nw[n - 1], pmin[n - 1] * FLOOR))
    return tot


def self_posterior(text, lang):
    d = _factory().create()
    d.n_trial = 25
    d.append(text)
    try:
        d._detect_block()
    except Exception:
        return 0.0
    return float(dict(zip(d.langlist, d.langprob)).get(lang, 0.0))


def rank(cells, candidates=None):
    """[(langue, confiance, texte décodé), ...] trié ; les confiances somment à 1."""
    cands = [l for l in (candidates or languages()) if has_profile(l)]
    if not cands or not any(cells):
        return []
    rows = []
    for l in cands:
        txt = decode(cells, l)
        rows.append((l, loglik(txt, l) + W_SELF * math.log(self_posterior(txt, l) + 1e-6), txt))
    m = max(r[1] for r in rows)
    z = sum(math.exp((r[1] - m) / TEMP) for r in rows)
    return sorted([(l, math.exp((s - m) / TEMP) / z, t) for l, s, t in rows], key=lambda r: -r[1])


def detect(cells, candidates=None, fallback="fr"):
    """-> (langue, confiance, classement). `fallback` si rien d'exploitable."""
    r = rank(cells, candidates)
    if not r:
        return fallback, 0.0, []
    return r[0][0], r[0][1], r
