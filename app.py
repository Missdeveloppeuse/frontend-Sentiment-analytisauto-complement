import json
import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

DOSSIER = Path(__file__).resolve().parent / "modeles"

st.set_page_config(page_title="Mes modèles NLP", page_icon="💬", layout="wide")



@st.cache_resource(max_entries=3)
def charger(nom):
    """Charge une seule fois le modèle et son tokenizer."""

    fichiers = {
        "sentiment": {
            "modele": "best_modelesimplernn.keras",
            "tokenizer": "tokenizer_sentiment.pkl"
        },
        "francais": {
            "modele": "lstmfrancais.h5",
            "tokenizer": "tokenizer_francais.pkl"
        },
        "wolof": {
            "modele": "lstmwolof.h5",
            "tokenizer": "tokenizer_wolof.pkl"
        }
    }

    fichiers_modele = fichiers[nom]

    modele = load_model(
        DOSSIER / fichiers_modele["modele"],
        compile=False
    )

    with open(DOSSIER / fichiers_modele["tokenizer"], "rb") as f:
        tokenizer = pickle.load(f)

    return modele, tokenizer


def remplir(cle, valeur):
    st.session_state[cle] = valeur


def exemples(cle, phrases):
    st.caption("Exemples")
    for i, phrase in enumerate(phrases):
        st.button(phrase, key=f"{cle}_{i}", on_click=remplir, args=(cle, phrase))


# ---------- Sentiment ----------
def restaurer_apostrophes(text):
    # "j ai" -> "j'ai" (les apostrophes étaient conservées à l'entraînement)
    return re.sub(r"\b(qu|[ldnjmtsc]) (?=\w)", r"\1'", text)


def preprocess(text, tokenizer, maxlen):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\b(qu|[ldnjmtsc])'\s*", r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = restaurer_apostrophes(text)
    seq = tokenizer.texts_to_sequences([text])
    return pad_sequences(seq, maxlen=maxlen)


def page_sentiment():
    st.title("Analyse de sentiment de tweets en français")
    st.write("Classification Positive / Negative")
    modele, tokenizer = charger("sentiment")
    modele, tokenizer = charger("sentiment")
    maxlen = modele.input_shape[1]

    texte = st.text_area("Tweet", key="tweet", placeholder="Écrivez un tweet en français...")
    st.button("Analyser", type="primary")
    exemples("tweet", [
        "Aucun argument n'est nécessaire, il y en a un pour vous",
        "Je suis vraiment content de ma journée !",
        "Je n'arrive jamais à dormir, c'est horrible",
        "Ce service est nul, je ne reviendrai plus",
    ])
    if texte.strip():
        x = preprocess(texte, tokenizer, maxlen)
        proba = float(modele.predict(x, verbose=0)[0][0])
        st.subheader("Positive" if proba >= 0.5 else "Negative")
        st.progress(proba, text=f"Positive : {proba:.1%}")
        st.progress(1 - proba, text=f"Negative : {1 - proba:.1%}")


# ---------- Auto-complétion ----------
def probabilites_mot_suivant(texte, modele, tokenizer):
    sequence = tokenizer.texts_to_sequences([texte])[0]
    sequence = pad_sequences([sequence], maxlen=modele.input_shape[1], padding="pre")
    probas = modele.predict(sequence, verbose=0)[0]
    probas[0] = 0  # l'indice 0 est le padding, pas un mot
    return probas


def page_completion(nom, titre, phrases):
    st.title(titre)
    modele, tokenizer = charger(nom)
    cle = f"texte_{nom}"
    gauche, droite = st.columns(2)

    with gauche:
        texte = st.text_input("Début de la phrase", key=cle,
                              help="Appuyez sur Entrée pour actualiser les suggestions.")
        nb_mots = st.slider("Nombre de mots à générer", 1, 30, 10, key=f"nb_{nom}")
        if st.button("Compléter", type="primary", key=f"go_{nom}") and texte.strip():
            resultat = texte
            for _ in range(nb_mots):
                probas = probabilites_mot_suivant(resultat, modele, tokenizer)
                resultat += " " + tokenizer.index_word[int(np.argmax(probas))]
            st.success(resultat)
        exemples(cle, phrases)

    with droite:
        st.subheader("Mots suivants suggérés")
        if texte.strip():
            probas = probabilites_mot_suivant(texte, modele, tokenizer)
            for i in np.argsort(probas)[::-1][:5]:
                p = float(probas[i])
                st.progress(p, text=f"{tokenizer.index_word[int(i)]} : {p:.1%}")


PAGES = {
    "Sentiment (français)": page_sentiment,
    "Auto-complétion français": lambda: page_completion(
        "francais", "Auto-complétion en français avec un LSTM",
        ["les morceaux de", "quelques jours plus tard", "il est"]),
    "Auto-complétion wolof": lambda: page_completion(
        "wolof", "Auto-complétion en wolof avec un LSTM",
        ["nit ñu bari", "jamono di", "ñoom ñépp"]),
}

choix = st.sidebar.radio("Application", list(PAGES))
try:
    PAGES[choix]()
except (FileNotFoundError, ValueError) as e:
    st.error(f"Impossible de charger ou d'utiliser le modèle : {e}")