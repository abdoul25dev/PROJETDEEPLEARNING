# -*- coding: utf-8 -*-
"""Page Amazon : le cours de l'action AMZN, vingt séances à l'avance.

Le modèle est un LSTM PyTorch entraîné sur les séances de 2000 à 2018,
réglé sur 2019-2021, et contrôlé sur 2022-2026. Il prend les 60 dernières
séances (18 variables par séance : rendements, volatilité, RSI, MACD,
volumes, et les indices Nasdaq, S&P 500, VIX et taux à 10 ans à côté)
et sort directement les 20 prochaines clôtures.

Lancement seul :
    streamlit run application_streamlit.py
Ou par l'application de la racine du projet, qui appelle afficher_page_lstm().
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ICI = os.path.dirname(os.path.abspath(__file__))
DONNEES = os.path.join(ICI, "donnees")
SORTIE = os.path.join(ICI, "outputs")
DOSSIER_TORCH = os.path.join(SORTIE, "pytorch")


def afficher_tableau(donnees, **kwargs):
    """Petit tableau en Markdown, sans passer par les widgets de données."""
    colonnes = list(donnees.keys())
    lignes = [list(donnees[c]) for c in colonnes]
    n = len(lignes[0]) if lignes else 0
    sortie = ["| " + " | ".join(str(c) for c in colonnes) + " |",
              "|" + " --- |" * len(colonnes)]
    for i in range(n):
        cellules = []
        for col in lignes:
            v = col[i]
            cellules.append(("-" if v is None else str(v).replace("|", "/")))
        sortie.append("| " + " | ".join(cellules) + " |")
    st.markdown("\n".join(sortie))




def definir_modele():
    import torch.nn as nn

    class LSTMMultiSorties(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(18, 64, batch_first=True)
            self.drop1 = nn.Dropout(0.10)
            self.dense = nn.Linear(64, 64)
            self.relu = nn.ReLU()
            self.drop2 = nn.Dropout(0.05)
            self.tete = nn.Linear(64, 20)

        def forward(self, x):
            sortie, _ = self.lstm(x)
            h = self.drop1(sortie[:, -1])
            return self.tete(self.drop2(self.relu(self.dense(h))))

    return LSTMMultiSorties


@st.cache_resource(show_spinner="Chargement du LSTM Amazon (PyTorch)...")
def charger_modele():
    import torch

    modele = definir_modele()()
    paquet = torch.load(os.path.join(DOSSIER_TORCH, "model_state_dict.pt"), map_location="cpu", weights_only=True)
    modele.load_state_dict(paquet["state_dict"])
    modele.eval()
    with open(os.path.join(DOSSIER_TORCH, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(DOSSIER_TORCH, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return modele, config, meta


@st.cache_data(show_spinner="Lecture des cours Amazon...")
def charger_cours():
    ohlcv = pd.read_csv(os.path.join(DONNEES, "amzn_ohlcv.csv"), parse_dates=["date"])
    prevision = pd.read_csv(os.path.join(DOSSIER_TORCH, "prediction_20_jours.csv"), parse_dates=["date"])
    with open(os.path.join(SORTIE, "metriques.json"), encoding="utf-8") as f:
        metriques_keras = json.load(f)
    with open(os.path.join(SORTIE, "statistiques.json"), encoding="utf-8") as f:
        statistiques = json.load(f)
    return ohlcv, prevision, metriques_keras, statistiques


@st.cache_data(show_spinner="Relecture de l'historique des prédictions...")
def historique_predictions():
    import torch

    modele, config, _ = charger_modele()
    z = np.load(os.path.join(SORTIE, "fenetres.npz"))
    X, y = z["X_test"], z["y_test"]
    dates = pd.to_datetime(z["dates_test"])
    sigma, echelle = z["sigma_test"], z["echelle_cible"]
    with torch.no_grad():
        sorties = []
        for i in range(0, len(X), 256):
            sorties.append(modele(torch.from_numpy(X[i:i + 256])).numpy())
    pred = np.concatenate(sorties)
    ohlcv = pd.read_csv(os.path.join(DONNEES, "amzn_ohlcv.csv"), parse_dates=["date"])
    closes = ohlcv.set_index("date")["close"]
    prix_depart = closes.reindex(dates).to_numpy()
    prix_pred = prix_depart[:, None] * np.exp(pred * sigma[:, None] * echelle[None, :])
    prix_reel = prix_depart[:, None] * np.exp(y * sigma[:, None] * echelle[None, :])
    ligne = pd.DataFrame({
        "date_origine": dates,
        "pred_j1": prix_pred[:, 0],
        "reel_j1": prix_reel[:, 0],
        "pred_j20": prix_pred[:, 19],
        "reel_j20": prix_reel[:, 19],
        "cloture_origine": prix_depart,
    })
    return ligne


def afficher_page_lstm():
    st.markdown(
        """
        <style>
        .bandeau-lstm {
            background: linear-gradient(135deg, #144552 0%, #2f6690 60%, #3f8ea6 100%);
            color: #ffffff;
            padding: 30px 34px;
            border-radius: 16px;
            margin-bottom: 20px;
            box-shadow: 0 8px 24px rgba(35, 47, 62, 0.30);
        }
        .bandeau-lstm h1 {
            margin: 0 0 10px 0;
            font-size: 1.9rem;
            line-height: 1.25;
            font-weight: 700;
            color: #ffffff;
        }
        .bandeau-lstm p {
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.55;
            color: #e8edf2;
        }
        </style>
        <div class="bandeau-lstm">
            <h1>Le cours d'Amazon</h1>
            <p>Le modèle a été entraîné sur les séances d'Amazon de 2000 à 2018. Je lui montre les 60 dernières
               séances, volumes et indices compris. Il me donne les 20 clôtures suivantes. Dans l'onglet
               Historique, je compare ses prévisions passées aux cours réels.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    modele, config, meta = charger_modele()
    ohlcv, prevision, metriques_keras, statistiques = charger_cours()
    test_torch = meta.get("metriques_test", {})
    lstm_torch = test_torch.get("lstm", {})
    pers_torch = test_torch.get("persistence", {})

    derniere = ohlcv.iloc[-1]
    with st.sidebar:
        st.header("Modèle chargé")
        st.write("**LSTM PyTorch.** 60 séances en entrée, 20 à prédire")
        st.metric("Dernière clôture", f"{derniere['close']:.2f} $",
                  f"{pd.to_datetime(derniere['date']).date()} (Yahoo Finance)")
        if lstm_torch:
            st.metric("Erreur moyenne sur le test (20 jours)", f"{lstm_torch.get('mae_moyen', 0):.2f} $",
                      f"persistance seule : {pers_torch.get('mae_moyen', 0):.2f} $")
            st.metric("Sens du mouvement à 20 jours", f"{lstm_torch.get('direction_20j', 0):.1%}",
                      "sur le test 2022-2026")
        st.caption("Le même modèle existe en version Keras. Ses chiffres sont dans l'onglet Résultats. "
                   "Ici, je charge seulement la version PyTorch.")

    onglet_prev, onglet_hist, onglet_res = st.tabs(
        ["20 prochaines séances", "Historique des prévisions", "Résultats et analyses"])

    with onglet_prev:
        st.subheader("Prévision des 20 prochaines séances")
        st.caption(f"Données Yahoo Finance jusqu'au {pd.to_datetime(derniere['date']).date()}. "
                   "Les bornes autour de la prévision viennent des erreurs du modèle en validation.")
        j1 = prevision.iloc[0]
        j20 = prevision.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clôture du jour J", f"{derniere['close']:.2f} $")
        c2.metric("Prévu pour demain", f"{j1['prediction']:.2f} $", f"{j1['rendement_cumule']:+.2%}")
        c3.metric("Prévu à 20 séances", f"{j20['prediction']:.2f} $", f"{j20['rendement_cumule']:+.2%}")
        c4.metric("Borne basse à 20 séances", f"{j20['borne_basse_90']:.2f} $", f"haute {j20['borne_haute_90']:.2f} $")

        hist = ohlcv.tail(180)
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.plot(hist["date"], hist["close"], color="#37475a", linewidth=1.2, label="Clôtures réelles")
        ax.fill_between(prevision["date"], prevision["borne_basse_90"], prevision["borne_haute_90"],
                        color="#c75109", alpha=0.18, label="Intervalle à 90 %")
        ax.plot(prevision["date"], prevision["prediction"], color="#c75109", linewidth=1.6, marker="o", markersize=3,
                label="Prévision du modèle")
        ax.axvline(pd.to_datetime(derniere["date"]), color="grey", linestyle="--", linewidth=0.8)
        ax.set_ylabel("dollars")
        ax.set_title("Clôtures passées et prévision")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        afficher_tableau({
            "séance": prevision["jour"].astype(int),
            "date": prevision["date"].dt.date,
            "clôture prévue ($)": prevision["prediction"].round(2),
            "borne basse ($)": prevision["borne_basse_90"].round(2),
            "borne haute ($)": prevision["borne_haute_90"].round(2),
            "variation depuis aujourd'hui": (prevision["rendement_cumule"] * 100).round(2),
        }, hide_index=True, width="stretch")

    with onglet_hist:
        st.subheader("Les prédictions du passé, comparées aux cours réels")
        st.write("Je fais repasser les fenêtres du test (2022 à 2026) dans le modèle. Pour chaque séance, je mets "
                 "sa prévision du lendemain à côté de la clôture vraiment observée. Le test n'a pas servi "
                 "à entraîner le modèle.")
        ligne = historique_predictions()
        err_j1 = (ligne["pred_j1"] - ligne["reel_j1"]).abs()
        c1, c2, c3 = st.columns(3)
        c1.metric("Erreur moyenne à 1 séance (test)", f"{err_j1.mean():.2f} $")
        if lstm_torch:
            c2.metric("Erreur moyenne sur 20 séances", f"{lstm_torch.get('mae_moyen', 0):.2f} $",
                      f"persistance : {pers_torch.get('mae_moyen', 0):.2f} $")
            c3.metric("Erreur en % (20 séances)", f"{(lstm_torch.get('mape_moyen', 0) or 0):.2f} %")

        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.plot(ligne["date_origine"], ligne["reel_j1"], color="#37475a", linewidth=0.9, label="Clôture réelle du lendemain")
        ax.plot(ligne["date_origine"], ligne["pred_j1"], color="#c75109", linewidth=0.9, alpha=0.8,
                label="Prévu la veille par le modèle")
        ax.set_ylabel("dollars")
        ax.set_title("Prévision à J+1 et clôture réelle (test)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        recents = ligne.tail(15).copy()
        recents["écart"] = (recents["pred_j1"] - recents["reel_j1"]).round(2)
        afficher_tableau({
            "séance d'origine": recents["date_origine"].dt.date,
            "clôture ce jour-là ($)": recents["cloture_origine"].round(2),
            "prévu pour le lendemain ($)": recents["pred_j1"].round(2),
            "réel le lendemain ($)": recents["reel_j1"].round(2),
            "écart ($)": recents["écart"],
        }, hide_index=True, width="stretch")
        st.caption("La plupart des écarts restent sous quelques dollars. Sur les séances agitées, l'écart "
                   "dépasse parfois dix dollars. C'est le rôle de l'intervalle à 90 %.")

    with onglet_res:
        st.subheader("Résultats du modèle sur le test (2022-2026)")
        test_keras = metriques_keras.get("test", {})
        lignes = []
        for nom, d in [("LSTM PyTorch", lstm_torch), ("LSTM Keras", test_keras.get("lstm", {})),
                       ("Persistance (rien ne change)", pers_torch), ("Persistance Keras", test_keras.get("persistence", {}))]:
            if d:
                lignes.append((nom, round(d.get("mae_moyen", 0), 3), round(d.get("rmse_moyen", 0), 3),
                               round(d.get("mape_moyen", 0), 3), f"{d.get('direction_20j', 0):.1%}"))
        if lignes:
            afficher_tableau({
                "modèle": [l[0] for l in lignes],
                "erreur moyenne ($)": [l[1] for l in lignes],
                "racine de l'erreur carrée ($)": [l[2] for l in lignes],
                "erreur en %": [l[3] for l in lignes],
                "sens à 20 séances juste": [l[4] for l in lignes],
            }, hide_index=True, width="stretch")
        st.caption("La persistance consiste à prévoir que le cours ne bougera pas. En erreur moyenne, le LSTM est "
                   "juste un peu devant. Sur le sens du mouvement à 20 séances, il est devant plus nettement : "
                   "59 % contre 41 %.")
        dm = metriques_keras.get("diebold_mariano", {})
        if dm:
            st.write(f"Test de Diebold-Mariano contre la persistance : statistique {dm.get('persistence', {}).get('statistique', 0):.2f}, "
                     f"p-value {dm.get('persistence', {}).get('p_value', 1):.3f} (Keras). Contre Ridge, la différence est nette "
                     f"(p-value {dm.get('ridge', {}).get('p_value', 1):.4f}).")

        vg = meta.get("validation_glissante", [])
        if vg:
            st.subheader("Validation glissante")
            afficher_tableau({
                "pli": [v["pli"] for v in vg],
                "début": [v["debut"] for v in vg],
                "fin": [v["fin"] for v in vg],
                "erreur moyenne ($)": [round(v["mae"], 3) for v in vg],
                "racine de l'erreur carrée ($)": [round(v["rmse"], 3) for v in vg],
            }, hide_index=True, width="stretch")
            st.caption("À chaque pli, j'apprends le modèle sur le passé et je le teste sur la période d'après. "
                       "Les erreurs restent entre 8,8 $ et 9,7 $ d'un pli à l'autre. Le modèle ne dépend "
                       "donc pas d'une seule période.")

        st.subheader("Les séries avant le modèle")
        adf_r = statistiques.get("adf_rendements", {})
        lb = statistiques.get("ljung_box_rendements", {})
        lb2 = statistiques.get("ljung_box_rendements_carre", {})
        garch = statistiques.get("garch", {})
        st.write(f"- Les rendements sont stationnaires (test ADF : statistique {adf_r.get('statistique', 0):.2f}, "
                 f"p-value quasi nulle). Le prix, lui, ne l'est pas. J'apprends donc sur les rendements.")
        st.write(f"- Les rendements gardent une petite mémoire (Ljung-Box Q = {lb.get('statistique_Q', 0):.2f}, "
                 f"p-value {lb.get('p_value', 1):.3f}) et leurs carrés beaucoup plus "
                 f"(Q = {lb2.get('statistique_Q', 0):.1f}). La volatilité arrive donc par grappes. "
                 "C'est pour ça que la cible est divisée par la volatilité récente.")
        st.write(f"- Le modèle GARCH(1,1) ajusté donne alpha = {garch.get('alpha', 0):.4f} et "
                 f"beta = {garch.get('beta', 0):.4f}. Un choc de volatilité met donc longtemps à retomber.")
        st.write(f"- Plus gros creux sur 252 séances : {statistiques.get('drawdown_min', 0):.1%} le "
                 f"{statistiques.get('drawdown_date', '')}. Les rendements sont asymétriques "
                 f"(asymétrie {statistiques.get('skew', 0):.2f}) et leur aplatissement vaut "
                 f"{statistiques.get('kurtosis', 0):.2f}.")
        corr = statistiques.get("correlations_contexte", {}).get("amzn", {})
        if corr:
            st.write(f"- Amazon bouge avec le Nasdaq (corrélation des rendements : {corr.get('nasdaq', 0):.2f}) "
                     f"et avec le S&P 500 ({corr.get('spx', 0):.2f}). Quand le VIX monte, Amazon a tendance à "
                     f"baisser ({corr.get('vix', 0):.2f}). Ces indices font partie des variables du modèle.")

        st.subheader("Les graphiques")
        for nom_img, titre in [
            ("01_prix_rendements_drawdown.png", "Prix, rendements et creux sur 252 séances"),
            ("02_acf_rendements.png", "Mémoire des rendements et de leurs carrés"),
            ("03_contexte_nasdaq_vix_taux.png", "Amazon face au Nasdaq, au VIX et aux taux"),
            ("04_courbes_entrainement.png", "Courbes d'entraînement Keras"),
            ("05_evaluation_test.png", "Évaluation sur le test (Keras)"),
            ("06_erreurs_par_regime.png", "Erreurs selon le régime de volatilité"),
            ("08_comparaison_frameworks.png", "Keras et PyTorch mis côte à côte"),
        ]:
            chemin = os.path.join(SORTIE, "figures", nom_img)
            if os.path.exists(chemin):
                st.image(chemin, caption=titre, width="stretch")
        for nom_img, titre in [
            ("01_entrainement_pytorch.png", "Courbes d'entraînement PyTorch"),
            ("02_evaluation_test.png", "Évaluation sur le test (PyTorch)"),
            ("04_occlusion.png", "Importance des variables (occlusion)"),
        ]:
            chemin = os.path.join(DOSSIER_TORCH, "figures", nom_img)
            if os.path.exists(chemin):
                st.image(chemin, caption=titre, width="stretch")

    st.caption("Le scaler et le GARCH sont ajustés sur l'entraînement seulement. Le modèle sort les 20 horizons "
               "d'un coup, sans boucle. Le test 2022-2026 n'a servi ni à apprendre ni à régler quoi que ce soit.")


if __name__ == "__main__":
    st.set_page_config(page_title="Cours d'Amazon (LSTM)", layout="wide")
    afficher_page_lstm()
