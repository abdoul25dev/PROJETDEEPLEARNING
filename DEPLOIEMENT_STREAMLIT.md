# Déploiement sur Streamlit Community Cloud

Guide complet du projet **Radiographies du thorax + cours d'Amazon**.
Objectif : un dépôt Git léger (sans le jeu Kaggle de 3 Go), des dépendances
prêtes et un déploiement qui fonctionne du premier coup.

---

## 1. Ce qui part dans Git, ce qui reste dehors

Le fichier `.gitignore` à la racine fait déjà le tri :

| Contenu | Taille | Dans Git ? | Pourquoi |
|---|---:|---|---|
| `Data/train/` (Kaggle) | ~1,6–3 Go | **Non** | Entraînement uniquement, jamais lu par l'application |
| `Data/test/` | ~530 Mo | **Non** | Split interne, pas nécessaire en ligne |
| `Data/external_test/` | ~10 Mo | **Oui** | Demandé : sert d'exemples au CNN dans l'application |
| `poids_preentraines/RadImageNet-ResNet50_notop.pth` | 90 Mo | **Non** | Ré-entraînement uniquement |
| `Baseline CNN/.../tensors/*.npy` | 287 Mo | **Non** | Vecteurs d'images déjà préparés |
| `Transfert Learning/outputs/tensorflow/` | ~564 Mo | **Non** | Exports Keras/TF non utilisés par l'app |
| Doublons ONNX / safetensors / TorchScript / `*.keras` | ~300 Mo | **Non** | L'app lit seulement les `.pt` PyTorch |
| `poids.pt`, `model_state_dict.pt`, `ood_params.npz`, `metadata.json`, figures | ~130 Mo | **Oui** | Nécessaires au fonctionnement en ligne |

Rien n'est supprimé du disque : Git ignore, c'est tout. Pour voir pourquoi un
fichier est ignoré :

```powershell
git check-ignore -v "Data/train"
```

---

## 2. Mettre le projet sur GitHub

### 2.1 Créer le dépôt local

```powershell
cd "D:\SN DEEP LEARNING"
git init
git add .
git status
```

`git status` ne doit **pas** afficher `Data/train` ni `Data/test`.
Compter les fichiers et vérifier les gros fichiers versionnés :

```powershell
(git diff --cached --name-only | Measure-Object).Count
git diff --cached --name-only | Select-String "poids.pt|model_state_dict.pt|ood_params"
```

Le plus gros fichier versionné est `poids.pt` (~91 Mo) : sous la limite dure de
100 Mo par fichier de GitHub. C'est pour cela qu'il ne faut **jamais** retirer
les lignes du `.gitignore` concernant les doublons ONNX/safetensors/TF.

### 2.2 Créer le dépôt distant et pousser

1. Sur <https://github.com> : **New repository**, nom au choix
   (par ex. `radiographies-amazon-streamlit`), **Public**, sans README ni
   `.gitignore` (ils existent déjà ici).
2. Puis :

```powershell
git commit -m "Projet pret pour Streamlit Cloud"
git branch -M main
git remote add origin https://github.com/<votre-compte>/<votre-depot>.git
git push -u origin main
```

En cas d'erreur « file exceeds GitHub's file size limit » : un fichier
volumineux a échappé au `.gitignore`. Le retirer de l'index, jamais du disque :

```powershell
git rm --cached "chemin/du/fichier"
git commit -m "Retire un artefact lourd de Git"
```

---

## 3. Créer l'application sur Streamlit Cloud

1. Aller sur <https://share.streamlit.io> et se connecter avec GitHub.
2. **Create app** (ou *New app*) → **Deploy a public app from GitHub**.
3. Renseigner :
   - **Repository** : `<votre-compte>/<votre-depot>`
   - **Branch** : `main`
   - **Main file path** : `app_streamlit.py`
4. Ouvrir **Advanced settings** :
   - **Python version : 3.12** ⚠️
     Ne pas choisir 3.14 : `torch==2.6.0+cpu` n'a pas de roue pour Python 3.14
     et le build échouerait. (En 2026, `runtime.txt` n'est **plus** lu par
     Streamlit Cloud : seule ce réglage compte.)
   - **Secrets** : aucun (l'application n'en utilise pas).
5. **Deploy**.

---

## 4. Dépendances (`requirements.txt`)

```txt
--index-url https://download.pytorch.org/whl/cpu
--extra-index-url https://pypi.org/simple

torch==2.6.0+cpu
torchvision==0.21.0+cpu

streamlit>=1.49,<2
numpy>=2.0,<2.3
pandas>=2.2,<3
matplotlib>=3.8,<4
opencv-python-headless>=4.10,<6
pillow>=10
```

Pourquoi c'est fait ainsi :

- **PyTorch CPU d'abord** : la roue Linux de `torch` sur PyPI embarque CUDA
  et plus de 2 Go de paquets `nvidia-*`. Avec l'index CPU : ~190 Mo, install
  rapide, et surtout la mémoire reste sous la limite de 1 Go de Streamlit
  Cloud. L'index CPU est mis en **premier** pour que `uv` (utilisé par
  Streamlit Cloud) le consulte avant PyPI.
- **`opencv-python-headless`** : pas besoin de `libGL` côté serveur, donc aucun
  paquet système à installer (`packages.txt` inutile).
- **Pas de TensorFlow, Keras, scikit-learn ni scipy** : l'application ne s'en
  sert pas. Chaque dépendance en moins, c'est du temps de build en moins et un
  risque de conflit en moins.

> Le premier build n'est pas instantané : il faut télécharger PyTorch (~190 Mo),
> soit environ 2 à 4 minutes une fois. Les redéploiements suivants réutilisent
> le cache (~30–60 s), et l'application répond ensuite normalement. C'est le
> minimum incompressible pour un modèle PyTorch : réduire encore signifierait
> réécrire l'inférence en ONNX, ce qui changerait le code de l'application.

---

## 5. Vérifier après le déploiement

1. La page d'accueil s'affiche avec les deux choix.
2. **Radiographies du thorax (CNN)** : le modèle « Transfert RadImageNet »
   se charge, un exemple de `Test externe` se lit, la Grad-CAM s'affiche.
3. Basculer sur « CNN depuis zéro » : il se charge aussi.
4. **Cours d'Amazon (LSTM)** : prévision, historique, figures.

Note : les exemples « Test fourni » n'apparaissent plus en ligne, car
`Data/test` n'est pas versionné. C'est normal : l'application les ignore
proprement (`os.path.isdir`) et propose les exemples de `external_test` et les
images hors domaine.

---

## 6. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| Build : `No matching distribution found for torch==2.6.0+cpu` | Python 3.14 sélectionné | Advanced settings → Python **3.12**, puis **Reboot app** |
| Build très long / mémoire dépassée pendant le build | Roue CUDA installée | Vérifier dans les logs du build que `torch-2.6.0+cpu` apparaît |
| `ModuleNotFoundError: No module named 'cv2'` / `'torch'` | Dépendances non installées (build en échec) | Corriger le build avant de relancer |
| `OSError: libgomp.so.1: cannot open shared object file` | Bibliothèque système absente | Créer `packages.txt` contenant `libgomp1`, puis redéployer |
| « This app has gone over its resource limits » | Limite de 1 Go de RAM atteinte | **Reboot app** ; ne pas garder plusieurs onglets lourds ouverts ; l'app ne charge un modèle qu'à l'ouverture de sa page |
| « Your app is in the oven » sans fin | Mauvais chemin de fichier principal | Vérifier `app_streamlit.py` à la racine du dépôt |
| Le push GitHub est refusé | Fichier > 100 Mo | `git rm --cached` le fichier, voir §2.2 |
| Les exemples « Test fourni » manquent | `Data/test` non versionné | Comportement normal, voir §5 |

---

## 7. Mettre à jour l'application

Chaque `git push` sur `main` redéploie automatiquement :

```powershell
git add .
git commit -m "Description du changement"
git push
```

En cas de doute, **Gérer l'app → Reboot app** depuis le tableau de bord
Streamlit Cloud.

---

## 8. Tester en local avant de pousser

```powershell
python -m pip install -r requirements.txt
streamlit run app_streamlit.py
```

Le poste local peut avoir des versions plus récentes (c'est normal) ; le
`requirements.txt` sert à reproduire un environnement propre comme celui du
cloud.
