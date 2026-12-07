# -*- coding: utf-8 -*-
"""Calcule, pour les deux modeles PyTorch, les parametres dont l'application a besoin :
temperature de calibration, seuils hors domaine (Mahalanobis + confiance),
resultats sur photos de validation modifiees, et images d'exemple hors domaine.

Les seuils et la temperature viennent de la validation uniquement.
Le test fourni ne sert qu'a mesurer les taux d'acceptation rapportes ensuite.

Lancement : python calibration_ood.py
"""
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(ICI)
BASELINE = os.path.join(PROJET, "Baseline CNN")
TL_DOSSIER = os.path.join(PROJET, "Transfert Learning", "outputs", "pytorch")
BASE_DOSSIER = os.path.join(BASELINE, "outputs", "from_scratch", "pytorch")
TENSEURS = os.path.join(BASELINE, "outputs", "from_scratch", "tensors")
TAILLE = 128
GRAINE = 42
rng = np.random.default_rng(GRAINE)

stats = json.loads(open(os.path.join(BASELINE, "outputs", "from_scratch", "stats_preparation.json"), encoding="utf-8").read())
CLASSES = stats["classes"]
MOYENNE = np.array(stats["moyenne"], dtype=np.float32)
ECART = np.array(stats["ecart"], dtype=np.float32)

X_train = np.load(os.path.join(TENSEURS, "train.npy"))
y_train = np.load(os.path.join(TENSEURS, "train_y.npy"))
X_val = np.load(os.path.join(TENSEURS, "val.npy"))
y_val = np.load(os.path.join(TENSEURS, "val_y.npy"))
X_test = np.load(os.path.join(TENSEURS, "test.npy"))
y_test = np.load(os.path.join(TENSEURS, "test_y.npy"))


# ------------------------------------------------------------------ modeles (memes definitions que les notebooks)
class RadioCNN(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(128, len(CLASSES)))

    def embedding(self, x):
        x = (x / 255.0 - self.mean) / self.std
        return torch.flatten(self.pool(self.features(x)), 1)

    def forward(self, x):
        return self.classifier(self.embedding(x))


class TeteTL(nn.Module):
    def __init__(self):
        super().__init__()
        self.reseau = nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, len(CLASSES)))

    def forward(self, x):
        return self.reseau(x)


class ModeleTransfert(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision import models
        tronc = models.resnet50(weights=None)
        tronc.fc = nn.Identity()
        self.tronc = tronc
        self.tete = TeteTL()
        self.register_buffer("moyenne_image", torch.tensor(MOYENNE).view(1, 3, 1, 1))
        self.register_buffer("ecart_image", torch.tensor(ECART).view(1, 3, 1, 1))
        self.register_buffer("moyenne_feat", torch.zeros(2048))
        self.register_buffer("ecart_feat", torch.ones(2048))

    def vecteur(self, x):
        x = (x / 255.0 - self.moyenne_image) / self.ecart_image
        return self.tronc(x)

    def forward(self, x):
        v = self.vecteur(x)
        return self.tete((v - self.moyenne_feat) / self.ecart_feat)


def charger_baseline():
    m = RadioCNN(MOYENNE, ECART)
    m.load_state_dict(torch.load(os.path.join(BASE_DOSSIER, "model_state_dict.pt"), map_location="cpu", weights_only=True))
    return m.eval()


def charger_tl():
    m = ModeleTransfert()
    m.load_state_dict(torch.load(os.path.join(TL_DOSSIER, "poids.pt"), map_location="cpu", weights_only=True))
    return m.eval()


@torch.no_grad()
def embeddings_logits(modele, images, kind):
    emb, log = [], []
    for i in range(0, len(images), 64):
        lot = torch.from_numpy(images[i:i + 64].astype(np.float32)).permute(0, 3, 1, 2)
        if kind == "baseline":
            e = modele.embedding(lot)
            l = modele.classifier(e)
        else:
            e = modele.vecteur(lot)
            l = modele.tete((e - modele.moyenne_feat) / modele.ecart_feat)
        emb.append(e.numpy().astype(np.float64))
        log.append(l.numpy().astype(np.float64))
    return np.concatenate(emb), np.concatenate(log)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(y, proba):
    conf = proba.max(axis=1)
    justes = (proba.argmax(axis=1) == y).astype(float)
    total = 0.0
    for bas, haut in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        masque = (conf > bas) & (conf <= haut)
        if masque.sum():
            total += masque.mean() * abs(justes[masque].mean() - conf[masque].mean())
    return float(total)


def temperature_val(logits, y):
    def nll(log_t):
        p = softmax(logits / np.exp(log_t))
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    res = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
    return float(np.exp(res.x))


def parametres_ood(emb_train, y_tr, emb_val, y_va, proba_val_cal):
    centroides = np.stack([emb_train[y_tr == c].mean(axis=0) for c in range(len(CLASSES))])
    centred = np.concatenate([emb_train[y_tr == c] - centroides[c] for c in range(len(CLASSES))])
    cov = centred.T @ centred / max(len(centred) - len(CLASSES), 1)
    # retrecissement vers une identite mise a l'echelle : la covariance est mal conditionnee en 2048 dimensions
    cov = 0.9 * cov + 0.1 * np.eye(cov.shape[0]) * float(np.mean(np.diag(cov)))
    precision = np.linalg.pinv(cov)

    def distances(emb):
        ds = []
        for c in range(len(CLASSES)):
            diff = emb - centroides[c]
            ds.append(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, precision, diff), 0.0)))
        return np.min(np.stack(ds, axis=1), axis=1)

    d_val = distances(emb_val)
    seuil_maha = float(np.percentile(d_val, 95))
    seuil_conf = float(np.percentile(proba_val_cal.max(axis=1), 5))
    return centroides, precision, seuil_maha, seuil_conf, distances


def corrompre(images, sorte):
    if sorte == "bruit":
        return np.clip(images.astype(np.float32) + rng.normal(0, 25, images.shape), 0, 255).astype(np.uint8)
    if sorte == "flou":
        return np.stack([cv2.GaussianBlur(im, (5, 5), 0) for im in images])
    if sorte == "plus sombre":
        return np.clip(images.astype(np.float32) * 0.7, 0, 255).astype(np.uint8)
    if sorte == "plus lumineux":
        return np.clip(images.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    if sorte == "rotation 10 degres":
        m = cv2.getRotationMatrix2D((TAILLE / 2, TAILLE / 2), 10, 1.0)
        return np.stack([cv2.warpAffine(im, m, (TAILLE, TAILLE), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)) for im in images])
    raise ValueError(sorte)


def melanger_pixels(images):
    return np.stack([im.reshape(-1, 3)[rng.permutation(im.shape[0] * im.shape[1])].reshape(im.shape) for im in images])


def traiter(nom, modele, kind, dossier, emb_train, emb_val, emb_test, logits_val):
    temperature = temperature_val(logits_val, y_val)
    proba_val = softmax(logits_val)
    proba_val_cal = softmax(logits_val / temperature)
    centroides, precision, seuil_maha, seuil_conf, distances = parametres_ood(emb_train, y_train, emb_val, y_val, proba_val_cal)
    emb_test_d = distances(emb_test)
    proba_test_cal_seuil = seuil_conf  # seuil de confiance fixe en validation

    robustesse = {}
    for sorte in ["bruit", "flou", "plus sombre", "plus lumineux", "rotation 10 degres"]:
        _, lg = embeddings_logits(modele, corrompre(X_val, sorte), kind)
        p = softmax(lg / temperature)
        robustesse[sorte] = {
            "accuracy": float(accuracy_score(y_val, p.argmax(axis=1))),
            "f1_macro": float(f1_score(y_val, p.argmax(axis=1), average="macro", zero_division=0)),
        }

    # images detruites (pixels melanges) : elles ne ressemblent plus a une radiographie
    idx = rng.choice(len(X_val), size=200, replace=False)
    emb_ood, logits_ood = embeddings_logits(modele, melanger_pixels(X_val[idx]), kind)
    d_val = distances(emb_val)
    d_ood = distances(emb_ood)
    y_ens = np.r_[np.ones(len(d_val)), np.zeros(len(d_ood))]
    auroc_maha = float(roc_auc_score(y_ens, -np.r_[d_val, d_ood]))
    conf_ens = np.r_[proba_val_cal.max(axis=1), softmax(logits_ood / temperature).max(axis=1)]
    auroc_conf = float(roc_auc_score(y_ens, conf_ens))

    def acceptation(dist, proba):
        ok_m = dist <= seuil_maha
        ok_c = proba.max(axis=1) >= proba_test_cal_seuil
        return {"mahalanobis": float(ok_m.mean()), "confiance": float(ok_c.mean()), "combine": float((ok_m & ok_c).mean())}

    # probabilites du test pour les taux d'acceptation : logits recalcules par embeddings_logits deja faits hors script quand kind tl
    infos = {
        "modele": nom,
        "temperature": temperature,
        "ece_validation_avant": ece(y_val, proba_val),
        "ece_validation_apres": ece(y_val, proba_val_cal),
        "seuil_mahalanobis": seuil_maha,
        "seuil_confiance": seuil_conf,
        "robustesse_corruptions_validation": robustesse,
        "ood_auroc": {"mahalanobis": auroc_maha, "confiance": auroc_conf},
        "acceptation": {"validation": acceptation(d_val, proba_val_cal)},
    }
    np.savez_compressed(
        os.path.join(dossier, "ood_params.npz"),
        centroides=centroides, precision=precision,
        seuil_distance_mahalanobis=seuil_maha, seuil_confiance=seuil_conf, temperature=temperature,
    )
    return infos, distances, proba_val_cal


def main():
    torch.set_num_threads(4)
    resultats = {}

    base = charger_baseline()
    emb_tr_b, _ = embeddings_logits(base, X_train, "baseline")
    emb_va_b, log_va_b = embeddings_logits(base, X_val, "baseline")
    emb_te_b, log_te_b = embeddings_logits(base, X_test, "baseline")
    infos_b, dist_b, _ = traiter("Baseline CNN PyTorch", base, "baseline", BASE_DOSSIER, emb_tr_b, emb_va_b, emb_te_b, log_va_b)
    infos_b["acceptation"]["test_fourni"] = {
        "mahalanobis": float((dist_b(emb_te_b) <= infos_b["seuil_mahalanobis"]).mean()),
        "confiance": float((softmax(log_te_b / infos_b["temperature"]).max(axis=1) >= infos_b["seuil_confiance"]).mean()),
    }
    infos_b["acceptation"]["test_fourni"]["combine"] = float(
        ((dist_b(emb_te_b) <= infos_b["seuil_mahalanobis"]) &
         (softmax(log_te_b / infos_b["temperature"]).max(axis=1) >= infos_b["seuil_confiance"])).mean())
    resultats["baseline_pytorch"] = infos_b
    json.dump(infos_b, open(os.path.join(BASE_DOSSIER, "robustesse.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Baseline PyTorch : T =", round(infos_b["temperature"], 3),
          "| AUROC hors domaine Mahalanobis =", round(infos_b["ood_auroc"]["mahalanobis"], 3),
          "| confiance =", round(infos_b["ood_auroc"]["confiance"], 3))
    del base, emb_tr_b, emb_va_b, emb_te_b

    tl = charger_tl()
    cache = np.load(os.path.join(TL_DOSSIER, "caracteristiques.npz"))
    emb_tr_t = cache["train"][:len(X_train)].astype(np.float64)  # les 4200 premieres images du cache sont les originales, dans le meme ordre
    emb_va_t = cache["val"].astype(np.float64)
    emb_te_t = cache["test"].astype(np.float64)
    # logits de validation via la tete et les tampons du modele charge
    with torch.no_grad():
        v = torch.from_numpy(emb_va_t.astype(np.float32))
        log_va_t = tl.tete((v - tl.moyenne_feat) / tl.ecart_feat).numpy().astype(np.float64)
        v = torch.from_numpy(emb_te_t.astype(np.float32))
        log_te_t = tl.tete((v - tl.moyenne_feat) / tl.ecart_feat).numpy().astype(np.float64)
    infos_t, dist_t, _ = traiter("Transfert RadImageNet PyTorch", tl, "tl", TL_DOSSIER, emb_tr_t, emb_va_t, emb_te_t, log_va_t)
    infos_t["acceptation"]["test_fourni"] = {
        "mahalanobis": float((dist_t(emb_te_t) <= infos_t["seuil_mahalanobis"]).mean()),
        "confiance": float((softmax(log_te_t / infos_t["temperature"]).max(axis=1) >= infos_t["seuil_confiance"]).mean()),
    }
    infos_t["acceptation"]["test_fourni"]["combine"] = float(
        ((dist_t(emb_te_t) <= infos_t["seuil_mahalanobis"]) &
         (softmax(log_te_t / infos_t["temperature"]).max(axis=1) >= infos_t["seuil_confiance"])).mean())
    resultats["transfert_pytorch"] = infos_t
    json.dump(infos_t, open(os.path.join(TL_DOSSIER, "robustesse.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Transfert PyTorch : T =", round(infos_t["temperature"], 3),
          "| AUROC hors domaine Mahalanobis =", round(infos_t["ood_auroc"]["mahalanobis"], 3),
          "| confiance =", round(infos_t["ood_auroc"]["confiance"], 3))

    # images d'exemple hors domaine, gardees avec l'application pour les montrer dans l'onglet dedie
    dossier_ex = os.path.join(ICI, "exemples_hors_domaine")
    os.makedirs(dossier_ex, exist_ok=True)
    une_radio = X_val[y_val == CLASSES.index("NORMAL")][0]
    Image.fromarray(np.clip(rng.normal(128, 60, (TAILLE, TAILLE, 3)), 0, 255).astype(np.uint8)).save(os.path.join(dossier_ex, "bruit.png"))
    damier = (((np.indices((TAILLE, TAILLE)).sum(axis=0) // 16) % 2) * 255).astype(np.uint8)
    Image.fromarray(np.repeat(damier[:, :, None], 3, axis=2)).save(os.path.join(dossier_ex, "damier.png"))
    Image.fromarray(melanger_pixels(une_radio[None])[0]).save(os.path.join(dossier_ex, "radio_pixels_melanges.png"))
    Image.fromarray(np.full((TAILLE, TAILLE, 3), 128, dtype=np.uint8)).save(os.path.join(dossier_ex, "image_grise_unie.png"))
    print("Exemples hors domaine enregistres dans", dossier_ex)

    json.dump(resultats, open(os.path.join(ICI, "calibration_app.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Parametres enregistres pour l'application.")


if __name__ == "__main__":
    main()
