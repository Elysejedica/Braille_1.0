import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2, numpy as np, streamlit as st
from src.pipeline import run_pipeline
from src.alphabets import languages, NAMES
from src.tts import text_to_speech

st.title("Lecture optique du braille")
st.sidebar.header("Réglages")
method = st.sidebar.selectbox("Méthode de lecture des points", ["auto", "points", "yolo", "learned", "digital", "classic"])
langs = ["auto"] + languages()
lang = st.sidebar.selectbox("Langue du braille", langs,
                            format_func=lambda c: "Détection automatique (recommandé)" if c == "auto" else f"{NAMES[c]} ({c})")
cands = None
if lang == "auto":
    cands = st.sidebar.multiselect("Langues possibles (vide = toutes)", languages(),
                                   format_func=lambda c: f"{NAMES[c]} ({c})") or None
use_clahe = st.sidebar.checkbox("CLAHE (mode classique)", False)

f = st.file_uploader("Photo de braille", type=["jpg", "jpeg", "png"])
if f:
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    try:
        out = run_pipeline(img, method=method, use_clahe=use_clahe, lang=lang, candidates=cands)
    except FileNotFoundError as e:
        st.error(str(e)); st.stop()
    st.image(out["annotated"][..., ::-1], caption="Détections")
    st.subheader("Texte")
    st.text(out["text"])
    if out["lang_auto"]:
        c = out["lang_confidence"]
        st.success(f"Langue détectée : {NAMES[out['lang']]} ({out['lang']}) — confiance {c:.0%}") if c >= 0.8 else \
            st.warning(f"Langue probable : {NAMES[out['lang']]} ({out['lang']}), confiance {c:.0%} seulement "
                       "(texte court ou ambigu). Vérifie ou choisis la langue à gauche.")
        if c < 0.8 and out["lang_ranking"]:
            with st.expander("Autres langues plausibles"):
                for l, p, t in out["lang_ranking"]:
                    st.write(f"**{NAMES[l]}** ({p:.0%}) : {t}")
    st.caption(f"mode {out['mode']} · {out['timing']['total']*1000:.0f} ms")
    if out["text"].strip():
        try:
            st.audio(text_to_speech(out["text"].replace("\n", ". "),
                     os.path.join(tempfile.gettempdir(), "braille.mp3"), lang=out["lang"]))
        except Exception as e:
            st.warning(f"Audio indisponible (Internet requis pour gTTS, ou langue non gérée) : {e}")
