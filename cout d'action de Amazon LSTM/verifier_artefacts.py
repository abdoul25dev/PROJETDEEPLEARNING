# -*- coding: utf-8 -*-
"""Vérification indépendante des artefacts produits par les notebooks 01 à 04.

Ne réentraîne rien : recharge les fichiers sauvegardés, rejoue la prévision
à 20 jours à partir du seul dossier modèle, compare au CSV écrit, et
contrôle la parité ONNX côté Keras. Sortie : lignes OK / ÉCHEC.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import lstm_amzn as m

OK = True


def controle(nom, condition, detail=""):
    global OK
    etat = "OK  " if condition else "ÉCHEC"
    if not condition:
        OK = False
    print(f"[{etat}] {nom} {detail}")


# --- Fichiers attendus -------------------------------------------------------
attendus = [
    "donnees/amzn_ohlcv.csv", "donnees/contextes_ohlcv.csv",
    "donnees/provenance.json", "donnees/amzn_features.csv",
    "outputs/fenetres.npz", "outputs/config_cible.json",
    "outputs/statistiques.json", "outputs/metriques.json",
    "outputs/prediction_20_jours.csv",
    "outputs/rapport_prediction_20_jours.md",
    "outputs/modele_final/lstm_amzn.keras",
    "outputs/modele_final/lstm_amzn.onnx",
    "outputs/modele_final/scaler.joblib",
    "outputs/modele_final/config.json",
    "outputs/modele_final/metadata.json",
    "outputs/pytorch/model.safetensors",
    "outputs/pytorch/lstm_amzn_torch.onnx",
    "outputs/pytorch/prediction_20_jours.csv",
]
for chemin in attendus:
    controle(f"présence {chemin}", os.path.exists(chemin))

if not OK:
    print("\nDes fichiers manquent, vérification arrêtée.")
    sys.exit(1)

config = json.load(open("outputs/modele_final/config.json", encoding="utf-8"))
controle("18 variables dans config.json", len(config["variables"]) == 18,
         str(config["variables"]))
controle("lookback 60 / horizon 20",
         config["lookback"] == 60 and config["horizon"] == 20)

# --- Reproduction de la prévision Keras depuis les seuls fichiers -----------
scaler = joblib.load("outputs/modele_final/scaler.joblib")
statistiques = json.load(open("outputs/statistiques.json", encoding="utf-8"))
amzn = pd.read_csv("donnees/amzn_ohlcv.csv", index_col=0, parse_dates=True)
ctx = m.lire_contextes("donnees")
df_inf = m.construire_variables_inference(
    amzn, m.aligner_contextes(amzn, ctx), statistiques)
controle("fenêtre d'inférence construite", len(df_inf) >= 60,
         f"dernière séance {df_inf.index[-1].date()}")

pred_rejouee = m.prevoir(df_inf, "outputs/modele_final",
                         np.array(config["echelle_cible"]),
                         utiliser_residus=True,
                         mode_cible=config["mode_cible"],
                         vol_reference=config["vol_reference"])
pred_csv = pd.read_csv("outputs/prediction_20_jours.csv", parse_dates=["date"])
ecart = np.abs(pred_rejouee["prediction"].to_numpy()
               - pred_csv["prediction"].to_numpy()).max()
controle("prévision rejouée = CSV (Keras)", ecart < 1e-6,
         f"écart max {ecart:.2e} USD")

# --- Parité ONNX Keras ---------------------------------------------------------
from tensorflow import keras
import onnxruntime as ort

modele = keras.models.load_model("outputs/modele_final/lstm_amzn.keras",
                                 compile=False)
fenetre = m.dernier_fenetre(df_inf, scaler)
session = ort.InferenceSession("outputs/modele_final/lstm_amzn.onnx",
                               providers=["CPUExecutionProvider"])
sortie_onnx = session.run(None, {"fenetre": fenetre})[0]
sortie_keras = modele.predict(fenetre, verbose=0)
ecart_onnx = float(np.max(np.abs(sortie_onnx - sortie_keras)))
controle("parité ONNX/Keras", ecart_onnx < 1e-4, f"écart max {ecart_onnx:.2e}")

# --- Cohérence métriques -------------------------------------------------------
metriques = json.load(open("outputs/metriques.json", encoding="utf-8"))
test = metriques["test"]
for nom in ("persistence", "moyenne_entrainement", "ridge", "lstm"):
    controle(f"métriques test présentes : {nom}", nom in test)
dm = metriques.get("diebold_mariano", {})
controle("test de Diebold-Mariano présent", bool(dm))

print("\nPrévision à 20 jours (Keras, modèle final) :")
print(pred_csv[["jour", "date", "prediction", "borne_basse_90",
                "borne_haute_90"]].round(2).to_string(index=False))
print("\nRésultat global :", "TOUT EST OK" if OK else "ÉCHECS À CORRIGER")
sys.exit(0 if OK else 1)
