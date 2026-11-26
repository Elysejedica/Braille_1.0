GTTS_CODE = {"he": "iw", "no": "no"}          # codes gTTS différents des nôtres


def text_to_speech(text, path="out.mp3", lang="fr"):
    """gTTS (nécessite Internet). Hors-ligne : remplacer par pyttsx3. Lève une exception si la langue n'est pas gérée."""
    from gtts import gTTS
    gTTS(text=text, lang=GTTS_CODE.get(lang, lang)).save(path)
    return path
