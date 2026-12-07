# -*- coding: utf-8 -*-
"""Lecture de radiographies du thorax : COVID-19, pneumonie ou rien du tout.

Deux modeles PyTorch au choix, dans la barre laterale :
  - le CNN appris depuis zero sur nos clichers ;
  - le transfert RadImageNet : le tronc ResNet50 vient d'un pretrainement
    medical officiel, seule la tete a ete apprise chez nous.

Dans les deux cas, le modele recoit l'image brute 0-255 (128x128) : la
normalisation est deja dans le modele. L'application corrige ensuite la
probabilite avec la temperature calculee en validation, et elle refuse
les images hors domaine (distance de Mahalanobis trop grande ou confiance
trop basse). Les seuils viennent de validation_calibration : voir
calibration_ood.py, lance une seule fois apres l'entrainement.

Lancement :
    streamlit run app.py
"""
import io
import json
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(ICI)
RACINE_DONNEES = os.path.join(os.path.dirname(PROJET), "Data")
DOSSIER_BASE = os.path.join(PROJET, "Baseline CNN", "outputs", "from_scratch", "pytorch")
DOSSIER_TL = os.path.join(PROJET, "Transfert Learning", "outputs", "pytorch")
TAILLE = 128
CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"]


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


NOMS = {"COVID19": "COVID-19", "NORMAL": "thorax sans infection reperee", "PNEUMONIA": "pneumonie"}

# ------------------------------------------------------------------ preparation de l'image (meme contrat que les notebooks)
def letterbox(image_pil):
    """Image quelconque -> 128x128, bandes noires sur les cotes, comme pendant l'entrainement."""
    im = np.asarray(image_pil.convert("RGB"))
    h, l = im.shape[:2]
    e = min(TAILLE / l, TAILLE / h)
    nl, nh = max(1, round(l * e)), max(1, round(h * e))
    interpolation = cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC
    im = cv2.resize(im, (nl, nh), interpolation)
    haut, gauche = (TAILLE - nh) // 2, (TAILLE - nl) // 2
    im = np.pad(im, ((haut, TAILLE - nh - haut), (gauche, TAILLE - nl - gauche), (0, 0)))
    return im.astype(np.uint8)


# ------------------------------------------------------------------ les deux modeles PyTorch
def definir_modeles():
    import torch
    import torch.nn as nn

    class RadioCNN(nn.Module):
        """CNN du Baseline : trois blocs de convolution, sortie 128 puis trois classes."""

        def __init__(self, moyenne, ecart):
            super().__init__()
            self.register_buffer("mean", torch.tensor(moyenne, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(ecart, dtype=torch.float32).view(1, 3, 1, 1))
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(128, 3))

        def embedding(self, x):
            x = (x / 255.0 - self.mean) / self.std
            return torch.flatten(self.pool(self.features(x)), 1)

        def forward(self, x):
            return self.classifier(self.embedding(x))

    class TeteTL(nn.Module):
        def __init__(self):
            super().__init__()
            self.reseau = nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 3))

        def forward(self, x):
            return self.reseau(x)

    class ModeleTransfert(nn.Module):
        """ResNet50 RadImageNet gele + tete ; vecteur() donne les 2048 caracteristiques brutes du tronc."""

        def __init__(self, moyenne, ecart):
            super().__init__()
            from torchvision import models

            tronc = models.resnet50(weights=None)
            tronc.fc = nn.Identity()
            self.tronc = tronc
            self.tete = TeteTL()
            self.register_buffer("moyenne_image", torch.tensor(moyenne, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("ecart_image", torch.tensor(ecart, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("moyenne_feat", torch.zeros(2048))
            self.register_buffer("ecart_feat", torch.ones(2048))

        def vecteur(self, x):
            x = (x / 255.0 - self.moyenne_image) / self.ecart_image
            return self.tronc(x)

        def forward(self, x):
            v = self.vecteur(x)
            return self.tete((v - self.moyenne_feat) / self.ecart_feat)

    return RadioCNN, ModeleTransfert


def stats_preparation():
    chemin = os.path.join(PROJET, "Baseline CNN", "outputs", "from_scratch", "stats_preparation.json")
    with open(chemin, encoding="utf-8") as f:
        s = json.load(f)
    return np.array(s["moyenne"], dtype=np.float32), np.array(s["ecart"], dtype=np.float32)


@st.cache_resource(show_spinner="Chargement du CNN appris depuis zero...")
def charger_baseline():
    import torch

    RadioCNN, _ = definir_modeles()
    moyenne, ecart = stats_preparation()
    modele = RadioCNN(moyenne, ecart)
    modele.load_state_dict(torch.load(os.path.join(DOSSIER_BASE, "model_state_dict.pt"),
                                      map_location="cpu", weights_only=True))
    return modele.eval()


@st.cache_resource(show_spinner="Chargement du modele RadImageNet (transfert)...")
def charger_tl():
    import torch

    _, ModeleTransfert = definir_modeles()
    moyenne, ecart = stats_preparation()
    modele = ModeleTransfert(moyenne, ecart)
    modele.load_state_dict(torch.load(os.path.join(DOSSIER_TL, "poids.pt"), map_location="cpu", weights_only=True))
    return modele.eval()


@st.cache_resource(show_spinner="Chargement des seuils hors domaine...")
def charger_parametres(dossier):
    z = np.load(os.path.join(dossier, "ood_params.npz"))
    with open(os.path.join(dossier, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    rob = {}
    chemin_rob = os.path.join(dossier, "robustesse.json")
    if os.path.exists(chemin_rob):
        with open(chemin_rob, encoding="utf-8") as f:
            rob = json.load(f)
    return dict(
        centroides=z["centroides"].astype(np.float64),
        precision=z["precision"].astype(np.float64),
        seuil_maha=float(z["seuil_distance_mahalanobis"]),
        seuil_conf=float(z["seuil_confiance"]),
        temperature=float(z["temperature"]),
        meta=meta, rob=rob,
    )


# ------------------------------------------------------------------ lecture d'un cliche
def lire(modele, kind, img128):
    import torch

    x = torch.from_numpy(np.ascontiguousarray(img128.transpose(2, 0, 1)).astype(np.float32))[None]
    with torch.no_grad():
        logits = modele(x).numpy().ravel().astype(np.float64)
        emb = (modele.embedding(x) if kind == "baseline" else modele.vecteur(x)).numpy().ravel().astype(np.float64)
    return logits, emb


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def controle_hors_domaine(emb, proba_calibree, params):
    distances = []
    for centre in params["centroides"]:
        diff = emb - centre
        distances.append(float(np.sqrt(max(diff @ params["precision"] @ diff, 0.0))))
    d_min = min(distances)
    confiance = float(proba_calibree.max())
    rejet_maha = d_min > params["seuil_maha"]
    rejet_conf = confiance < params["seuil_conf"]
    return dict(distance=d_min, confiance=confiance, rejet_maha=rejet_maha,
                rejet_conf=rejet_conf, hors_domaine=bool(rejet_maha or rejet_conf))


def grad_cam(modele, kind, img128, classe):
    import torch

    if kind == "baseline":
        derniere = [m for m in modele.features.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    else:
        derniere = [m for m in modele.tronc.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    garde = {}

    def crochet_avant(module, entree, sortie):
        garde["carte"] = sortie.detach()

    def crochet_arriere(module, grad_entree, grad_sortie):
        garde["grad"] = grad_sortie[0].detach()

    h1 = derniere.register_forward_hook(crochet_avant)
    h2 = derniere.register_full_backward_hook(crochet_arriere)
    try:
        modele.eval()
        x = torch.from_numpy(np.ascontiguousarray(img128.transpose(2, 0, 1)).astype(np.float32))[None]
        x.requires_grad_(True)
        logits = modele(x)
        modele.zero_grad(set_to_none=True)
        logits[0, classe].backward()
        carte = torch.relu((garde["carte"] * garde["grad"].mean(dim=(2, 3), keepdim=True)).sum(dim=1))[0]
        carte = (carte / (carte.max() + 1e-8)).detach().numpy()
        return cv2.resize(carte, (TAILLE, TAILLE))
    finally:
        h1.remove()
        h2.remove()


# ------------------------------------------------------------------ exemples fournis avec les donnees
def exemples():
    ex = []
    for etiquette, sous in [("Test fourni : COVID-19", ("test", "COVID19")),
                            ("Test fourni : thorax sain", ("test", "NORMAL")),
                            ("Test fourni : pneumonie", ("test", "PNEUMONIA")),
                            ("Test externe : COVID-19", ("external_test", "COVID19")),
                            ("Test externe : thorax sain", ("external_test", "NORMAL"))]:
        dossier = os.path.join(RACINE_DONNEES, *sous)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier) if f.lower().endswith((".jpg", ".jpeg", ".png")))
            if fichiers:
                ex.append((etiquette, os.path.join(dossier, fichiers[len(fichiers) // 2])))
    dossier_ood = os.path.join(ICI, "exemples_hors_domaine")
    if os.path.isdir(dossier_ood):
        for nom in sorted(os.listdir(dossier_ood)):
            if nom.lower().endswith(".png"):
                ex.append((f"Hors domaine : {nom}", os.path.join(dossier_ood, nom)))
    return ex


# ------------------------------------------------------------------ page
def afficher_page():

    st.markdown(
        """
        <style>
        .bandeau {
            background: linear-gradient(135deg, #144552 0%, #2f6690 60%, #3f8ea6 100%);
            color: #ffffff;
            padding: 30px 34px;
            border-radius: 16px;
            margin-bottom: 20px;
            box-shadow: 0 8px 24px rgba(20, 69, 82, 0.28);
        }
        .bandeau h1 {
            margin: 0 0 10px 0;
            font-size: 1.9rem;
            line-height: 1.25;
            font-weight: 700;
            color: #ffffff;
        }
        .bandeau p {
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.55;
            color: #e4f0f4;
        }
        </style>
        <div class="bandeau">
            <h1>Les radiographies du thorax</h1>
            <p>Je choisis le modèle dans la barre latérale. Je lui montre un cliché, il répond
               COVID-19, pneumonie, ou rien du tout. La carte Grad-CAM montre les zones qui ont
               le plus compté. Si le cliché ne ressemble pas à ceux de l'entraînement,
               je n'affiche pas de résultat.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    choix = st.sidebar.radio(
        "Modele a charger",
        ["Transfert RadImageNet (PyTorch)", "CNN depuis zero (PyTorch)"],
        help="Les deux modeles sont en PyTorch. On bascule de l'un a l'autre sans recharger la page.",
    )
    if choix.startswith("Transfert"):
        kind, dossier = "tl", DOSSIER_TL
        modele = charger_tl()
        nom_modele = "Transfert RadImageNet, tronc gele"
    else:
        kind, dossier = "baseline", DOSSIER_BASE
        modele = charger_baseline()
        nom_modele = "CNN appris depuis zero"

    if not (os.path.exists(os.path.join(dossier, "metadata.json")) and os.path.exists(os.path.join(dossier, "ood_params.npz"))):
        st.error("Fichiers du modele introuvables pour ce choix. Il faut d'abord terminer "
                 "l'entrainement puis lancer calibration_ood.py.")
        st.stop()
    params = charger_parametres(dossier)
    meta, rob = params["meta"], params["rob"]
    temperature = params["temperature"]

    with st.sidebar:
        st.header("Modele charge")
        st.write(f"**{nom_modele}**")
        st.write(f"Temperature de correction : **{temperature:.3f}** (calculee en validation)")
        m_val, m_test = meta["metriques_validation"], meta["metriques_test"]
        st.metric("Taux de bonne prediction en validation", f"{m_val['accuracy']:.3f}", f"F1 macro {m_val['f1_macro']:.3f}")
        st.metric("Taux de bonne prediction sur le test fourni", f"{m_test['accuracy']:.3f}", f"F1 macro {m_test['f1_macro']:.3f}")
        if meta.get("metriques_externes"):
            st.metric("Taux de bonne prediction sur le test externe", f"{meta['metriques_externes']['accuracy']:.3f}",
                      "autre jeu de donnees, jamais utilise pour regler le modele")
        st.caption("La temperature corrige les probabilites du modele. Elle a ete calculee en validation. "
                   "Les seuils hors domaine aussi.")

    onglet_pred, onglet_perf, onglet_ood = st.tabs(["Lecture d'un cliche", "Resultats", "Images hors domaine"])

    with onglet_pred:
        st.subheader("Cliche a lire")
        source = st.radio("D'ou vient le cliche ?", ["Envoyer mon cliche", "Prendre un exemple du projet"], horizontal=True)
        image_pil = None
        if source == "Envoyer mon cliche":
            verso = st.file_uploader("Radiographie JPG ou PNG (ou autre chose, pour essayer)", type=["jpg", "jpeg", "png"])
            if verso is not None:
                image_pil = Image.open(io.BytesIO(verso.getvalue()))
        else:
            ex = exemples()
            choix_ex = st.selectbox("Exemple du projet", [nom for nom, _ in ex])
            image_pil = Image.open(dict(ex)[choix_ex])

        if image_pil is not None:
            img128 = letterbox(image_pil)
            logits, emb = lire(modele, kind, img128)
            proba_brute = softmax(logits)
            proba_cal = softmax(logits / temperature)
            controle = controle_hors_domaine(emb, proba_cal, params)
            pred = int(proba_cal.argmax())

            c1, c2 = st.columns(2)
            with c1:
                st.image(image_pil, caption="Cliche envoye", width="stretch")
            with c2:
                st.image(img128, caption="Cliche prepare pour le modele : 128x128, bandes noires sur les cotes", width=256)

            if controle["hors_domaine"]:
                st.error("**Image hors domaine : je n'affiche pas de resultat.** Ce cliche ne ressemble pas aux "
                         "radiographies du thorax utilisees pour entrainer et valider le modele. "
                         f"Distance de Mahalanobis : {controle['distance']:.2f} (seuil : {params['seuil_maha']:.2f}). "
                         f"Confiance apres correction : {controle['confiance']:.3f} (seuil : {params['seuil_conf']:.3f}).")
            else:
                libelle = NOMS[CLASSES[pred]]
                if CLASSES[pred] == "NORMAL":
                    st.success(f"**Lecture : {libelle}.** Probabilite apres correction : {proba_cal[pred]:.1%} "
                               f"(probabilite brute du modele : {proba_brute[pred]:.1%}).")
                else:
                    st.error(f"**Lecture : {libelle}.** Probabilite apres correction : {proba_cal[pred]:.1%} "
                             f"(probabilite brute du modele : {proba_brute[pred]:.1%}).")

            for i, classe in enumerate(CLASSES):
                st.progress(float(proba_cal[i]), text=f"{NOMS[classe]} : {proba_cal[i]:.1%} (brute : {proba_brute[i]:.1%})")
            st.progress(min(controle["distance"] / params["seuil_maha"], 1.0),
                        text=f"Distance de Mahalanobis : {controle['distance']:.2f} sur un seuil de {params['seuil_maha']:.2f}. "
                             "Au-dessus du seuil, l'image est hors domaine.")

            with st.expander("Detail des calculs"):
                st.write(f"- Temperature utilisee : **T = {temperature:.3f}**, calculee sur la validation.")
                st.write(f"- Distance de Mahalanobis : {'rejetee' if controle['rejet_maha'] else 'acceptee'} "
                         f"({controle['distance']:.2f}, seuil de validation : {params['seuil_maha']:.2f}).")
                st.write(f"- Confiance apres correction : {'rejetee' if controle['rejet_conf'] else 'acceptee'} "
                         f"({controle['confiance']:.3f}, seuil de validation : {params['seuil_conf']:.3f}).")
                st.write("- L'image est refusee si **l'un des deux** controles echoue.")
                st.write("Les seuils viennent de la validation interne. Le test fourni et le test externe "
                         "n'ont pas servi a les fixer.")

            if st.button("Afficher la carte Grad-CAM"):
                try:
                    carte = grad_cam(modele, kind, img128, pred)
                    superpose = np.clip(0.55 * img128 + 0.45 * cv2.applyColorMap(
                        (carte * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1], 0, 255).astype(np.uint8)
                    cc1, cc2 = st.columns(2)
                    cc1.image(img128, caption="Cliche prepare (128x128)", width=256)
                    cc2.image(superpose, caption="Carte Grad-CAM. Les zones en rouge sont celles qui ont le plus compte pour la prediction. Ca ne prouve pas la cause.", width=256)
                except Exception as e:
                    st.error(f"La carte Grad-CAM n'a pas pu etre calculee pour ce cliche : {type(e).__name__} : {e}")
        else:
            st.info("Envoyez un cliche ou choisissez un exemple du projet pour lancer la lecture.")

    with onglet_perf:
        st.subheader(f"Resultats du modele charge ({nom_modele})")
        lignes = []
        for titre, key in [("Validation interne", "metriques_validation"), ("Test fourni", "metriques_test"),
                           ("Test externe", "metriques_externes")]:
            m = meta.get(key)
            if m:
                lignes.append((titre, round(m["accuracy"], 4), round(m["balanced_accuracy"], 4),
                               round(m["f1_macro"], 4), round(m["matthews"], 4),
                               (round(m["auc_ovr_macro"], 4) if m.get("auc_ovr_macro") else None)))
        afficher_tableau({
            "jeu de donnees": [l[0] for l in lignes],
            "taux de bonne prediction": [l[1] for l in lignes],
            "accuracy equilibree": [l[2] for l in lignes],
            "F1 macro": [l[3] for l in lignes],
            "coefficient de Matthews": [l[4] for l in lignes],
            "AUC globale": [l[5] for l in lignes],
        }, hide_index=True, width="stretch")
        st.write("F1 par classe sur le test fourni :")
        afficher_tableau({
            "classe": CLASSES,
            "precision": [round(meta["metriques_test"]["par_classe"][c]["precision"], 4) for c in CLASSES],
            "rappel": [round(meta["metriques_test"]["par_classe"][c]["rappel"], 4) for c in CLASSES],
            "F1": [round(meta["metriques_test"]["par_classe"][c]["f1"], 4) for c in CLASSES],
        }, hide_index=True, width="stretch")
        st.caption("Le test externe vient d'un autre jeu de données. Les chiffres ne sont donc pas les mêmes "
                   "qu'en validation. Il n'a servi à régler aucun paramètre.")

        if rob:
            st.subheader("Cliches de validation modifies")
            st.write("Ce sont des clichés de validation que j'ai modifiés après coup : bruit, flou, luminosité, "
                     "rotation. Le modèle ne les avait pas vus pendant l'entraînement.")
            corr = rob.get("robustesse_corruptions_validation", {})
            if corr:
                afficher_tableau({
                    "modification": list(corr.keys()),
                    "taux de bonne prediction": [round(v["accuracy"], 4) for v in corr.values()],
                    "F1 macro": [round(v["f1_macro"], 4) for v in corr.values()],
                }, hide_index=True, width="stretch")
            st.subheader("Correction des probabilites")
            st.write(f"La temperature vaut **T = {rob['temperature']:.3f}**, calculee sur la validation. "
                     f"L'erreur de calibration (ECE) en validation passe de {rob['ece_validation_avant']:.4f} avant "
                     f"correction a {rob['ece_validation_apres']:.4f} apres correction.")

        for nom_fichier, titre in [("courbes_apprentissage.png", "Courbes d'apprentissage"),
                                   ("matrices_confusion.png", "Matrices de confusion (validation et test fourni)"),
                                   ("gradcam_correctes.png", "Grad-CAM sur des lectures correctes du test")]:
            chemin_img = os.path.join(dossier, nom_fichier)
            if titre.startswith("Matrices") and kind == "tl":
                chemin_img = os.path.join(PROJET, "Transfert Learning", "outputs", "matrices_confusion_transfert.png")
            if os.path.exists(chemin_img):
                st.image(chemin_img, caption=titre, width="stretch")

    with onglet_ood:
        st.subheader("Quand l'application refuse de repondre")
        st.write(
            "Je calcule deux choses sur chaque cliché. D'abord sa distance, dans le réseau, au centre de la "
            "classe la plus proche. Ensuite la confiance du modèle après correction. Les centres des trois "
            "classes et la matrice de la distance sont dans `ood_params.npz`. "
            f"La distance doit rester sous {params['seuil_maha']:.2f}. La confiance doit rester au-dessus de "
            f"{params['seuil_conf']:.3f}. J'ai pris ces seuils en validation : chacun y accepte 95 % des clichés. "
            "Si un des deux contrôles échoue, je n'affiche pas de résultat."
        )
        if rob:
            acc = rob.get("acceptation", {})
            lignes_acc = []
            for jeu, cle in [("Validation interne", "validation"), ("Test fourni", "test_fourni")]:
                if cle in acc:
                    a = acc[cle]
                    lignes_acc.append((jeu, round(a["mahalanobis"], 3), round(a["confiance"], 3), round(a["combine"], 3)))
            if lignes_acc:
                afficher_tableau({
                    "jeu de donnees": [l[0] for l in lignes_acc],
                    "cliches acceptes (distance)": [l[1] for l in lignes_acc],
                    "cliches acceptes (confiance)": [l[2] for l in lignes_acc],
                    "cliches acceptes (les deux controles)": [l[3] for l in lignes_acc],
                }, hide_index=True, width="stretch")
            auroc = rob.get("ood_auroc", {})
            if auroc:
                st.write(f"J'ai opposé les clichés de validation à des images dont j'ai mélangé les pixels. Sur ce test, "
                         f"la distance sépare les deux groupes avec une aire sous la courbe de "
                         f"**{auroc['mahalanobis']:.3f}**, la confiance avec **{auroc['confiance']:.3f}**. "
                         "Ces images mélangées ne sont pas de vraies radiographies venues d'ailleurs. "
                         "Le chiffre donne juste une idée.")
        st.info("Dans l'onglet Lecture d'un cliche, on peut prendre un exemple hors domaine : "
                "bruit, damier, pixels melanges ou image grise unie.")

    st.caption("Pour le transfert, le tronc RadImageNet n'a pas été touché. Seule la tête a été apprise chez nous. "
               "Pour le CNN depuis zero, tout a été appris sur nos clichés. La température et les seuils viennent "
               "de la validation. Le test externe n'a servi qu'à mesurer le résultat.")


if __name__ == "__main__":
    st.set_page_config(page_title="Radiographies du thorax (CNN)", layout="wide")
    afficher_page()
