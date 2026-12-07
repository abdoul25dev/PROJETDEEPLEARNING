# -*- coding: utf-8 -*-
"""Page d'accueil du projet : deux modèles, au choix dans l'entête.

  - « CNN RADIOGRAPHIES MEDICALES » : les radiographies du thorax
    (COVID-19, pneumonie, thorax sain), Baseline et transfert RadImageNet.
  - « cout d'action de Amazon LSTM » : le cours d'Amazon à 20 séances.

Au départ, aucun modèle n'est chargé. Le modèle CNN ou le modèle LSTM
se charge seulement quand on ouvre sa page.

Lancement :
    streamlit run app_streamlit.py
"""
import importlib.util
import os
import sys

import streamlit as st

st.set_page_config(
    page_title="Radiographies du thorax et cours d'Amazon",
    layout="wide",
)

RACINE = os.path.dirname(os.path.abspath(__file__))
PAGE_CNN = os.path.join(RACINE, "CNN RADIOGRAPHIES MEDICALES", "Application Streamlit", "app.py")
PAGE_LSTM = os.path.join(RACINE, "cout d'action de Amazon LSTM", "application_streamlit.py")

NOM_CNN = "Radiographies du thorax (CNN)"
NOM_LSTM = "Cours d'Amazon (LSTM)"


def charger_page(nom_module, chemin_fichier):
    """Charge une page une seule fois, pour garder ses caches Streamlit."""
    if nom_module in sys.modules:
        return sys.modules[nom_module]
    spec = importlib.util.spec_from_file_location(nom_module, chemin_fichier)
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom_module] = module
    spec.loader.exec_module(module)
    return module


st.markdown(
    """
    <style>
    .entete-projet {
        background: linear-gradient(135deg, #144552 0%, #2f6690 55%, #232f3e 110%);
        color: #ffffff;
        padding: 20px 28px;
        border-radius: 16px;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(20, 69, 82, 0.28);
    }
    .entete-projet h1 {
        margin: 0 0 10px 0;
        font-size: 1.55rem;
        line-height: 1.25;
        font-weight: 700;
        color: #ffffff;
    }
    .entete-projet p {
        margin: 0;
        font-size: 1.02rem;
        line-height: 1.55;
        color: #e4f0f4;
    }
    .entete-projet .choix {
        margin-top: 14px;
        font-size: 0.95rem;
        color: #ffffff;
    }
    </style>
    <div class="entete-projet">
        <h1>Radiographies du thorax et cours d'Amazon</h1>
        <p>Le premier modèle lit des radiographies du thorax. Le second suit le cours
        d'Amazon et prévoit les vingt prochaines séances.</p>
        <p class="choix">Choisissez ci-dessous la page que vous voulez ouvrir.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

choix = st.radio(
    "Page à afficher",
    [NOM_CNN, NOM_LSTM],
    horizontal=True,
    help="Le modèle de l'autre page ne sera chargé que si vous ouvrez cette page.",
)

st.caption(
    "Au démarrage, aucun modèle n'est chargé. Le chargement se fait "
    "seulement au moment où vous ouvrez la page choisie."
)

if not os.path.exists(PAGE_CNN) or not os.path.exists(PAGE_LSTM):
    st.error("Page introuvable. Vérifiez que ce fichier se trouve bien à la "
             "racine du projet, à côté des dossiers "
             "« CNN RADIOGRAPHIES MEDICALES » et "
             "« cout d'action de Amazon LSTM ».")
    st.stop()

if choix == NOM_CNN:
    page_cnn = charger_page("page_cnn_radiographies", PAGE_CNN)
    page_cnn.afficher_page()
else:
    page_lstm = charger_page("page_lstm_amazon", PAGE_LSTM)
    page_lstm.afficher_page_lstm()
