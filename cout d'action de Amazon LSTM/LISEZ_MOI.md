# Cours d'Amazon : LSTM et prévision à 20 séances

Quatre notebooks, dans l'ordre où le travail a été fait :

1. **`01_analyse_et_preparation.ipynb`** : récupération Yahoo, contrôles de qualité, lecture statistique de la série, indicateurs causaux, découpage chronologique, écriture des fenêtres.
2. **`02_lstm_tensorflow_keras.ipynb`** : choix de l'architecture sur la validation, entraînement, évaluation sur le test intact, résistance aux chocs, validation glissante, prévision à 20 jours, sauvegarde Keras et ONNX.
3. **`03_lstm_pytorch.ipynb`** : le même LSTM en PyTorch, boucle d'entraînement explicite, mêmes métriques, carte d'occlusion, sauvegarde safetensors / state_dict / ONNX et prévision à 20 jours.
4. **`04_prediction_et_integration.ipynb`** : rechargement des deux paquets, comparaison Keras/PyTorch, contrôle des exports ONNX, service FastAPI et liste des contrôles avant mise en production.

`lstm_amzn.py` contient les fonctions utilisées par plus d'un notebook. `application_exemple.py` est écrit par le notebook 04. `outputs/` contient les figures, les métriques, les rapports, les fenêtres, le modèle Keras dans `modele_final/` et le modèle PyTorch dans `pytorch/`.

Le canevas est celui des notebooks CNN du projet (analyse, préparation, modèle, entraînement, évaluation, visualisation, sauvegarde) et le protocole est identique à celui du dossier ExxonMobil, pour que les deux titres se comparent honnêtement. Tout ce qui est propre à Amazon est signalé comme tel ci-dessous.

## Données

Ticker **AMZN**, Nasdaq, USD. Amazon.com, Inc. est la société fondée par Jeff Bezos en juillet 1994 à Seattle. Source : endpoint public `https://query1.finance.yahoo.com/v8/finance/chart/AMZN` en intervalles d'un jour, avec les événements `div,split`. Pas de clé d'API, pas de dépendance à `yfinance`. La période commence le 3 janvier 2000 et court jusqu'à la dernière séance disponible (6 772 séances brutes, 6 501 lignes exploitables après calcul des indicateurs).

Le choix de 2000 plutôt que l'introduction en bourse de mai 1997 : les années 1997-1999 sont celles d'une entreprise pré-profitable en pleine bulle spéculative, un régime sans rapport avec l'Amazon actuel. Commencer en 2000 donne 26 ans d'histoire homogène, assez pour traverser l'éclatement de la bulle internet, 2008, le covid et le choc des taux, tout en laissant les trois blocs chronologiques ci-dessous avec des chocs que l'entraînement ne connaît pas.

Quatre séries de contexte sont jointes sur le même calendrier : `^IXIC` (Nasdaq Composite), `^GSPC` (S&P 500), `^VIX` et `^TNX` (rendement américain à 10 ans, variable entrée en variation quotidienne). Amazon est une valeur de croissance : le Nasdaq donne le beta technologique, le S&P 500 le mouvement de marché large, le VIX la peur, et le taux à 10 ans le canal qui a frappé les valeurs de croissance en 2022 quand le taux sans risque remonte et que la valeur actualisée des résultats lointains baisse.

| Point | Choix | Raison |
|---|---|---|
| Cible | `close`, cours affiché | c'est le prix réellement coté |
| Dividendes | aucun sur toute l'histoire | Amazon n'en a jamais versé : `adjclose` est égal à `close` (écart maximum mesuré : 0,0 %) |
| Split | déjà corrigé par Yahoo dans les OHLC | le split 20:1 du 8 juin 2020 n'apparaît pas comme un effondrement de 95 % ; vérifié sur la série autour de la date |
| Contexte manquant | `ffill(limit=3)` vers l'avant seulement | un jour férié sur une série de contexte ne doit pas faire remonter une valeur future |
| Séance vide | une ligne écartée | un rendement nul artificiel fausserait la volatilité |

Le fichier `donnees/provenance.json` garde l'URL exacte, les paramètres, la date de récupération, le nombre de dividendes et de splits, et les empreintes SHA-256 des CSV. `donnees/amzn_ohlcv.csv` est la série brute, `donnees/contextes_ohlcv.csv` les quatre contextes.

## Ce que le modèle prédit

Pas le cours. Le vecteur des **20 rendements logarithmiques** `log(P[t+h]/P[t])`, `h = 1..20`, divisé par la volatilité `vol_20` de la séance `t`, puis par l'écart type de ce rapport sur l'entraînement. Le cours à `t+h` se reconstruit par `P[t] * exp(rendement_cumule_h)`, où `rendement_cumule_h` est la sortie de l'horizon `h` remise en unités : elle est déjà cumulée depuis `t`, il ne faut **pas** sommer les vingt sorties entre elles.

Prédire le niveau aurait deux défauts. Le cours est non stationnaire (le test ADF ne rejette pas la racine unitaire sur `log(prix)`, statistique 0,02) et un réseau qui prédit « à peu près le cours d'aujourd'hui » affiche une jolie courbe avec une erreur correcte sans rien apprendre. Les rendements, eux, sont stationnaires (ADF rejeté très largement), presque sans autocorrélation linéaire exploitable (Ljung-Box Q10 = 21,4, p ≈ 0,019 : rejet marginal sur 6 700 observations, autocorrélations individuelles faibles), mais leur variance est très autocorrélée (Q10 = 752 sur les rendements au carré) : c'est là que se loge la structure exploitable. La kurtosis mesurée est de 16,1, très loin des 3 d'une loi normale.

La prévision est **directe et multi-sorties** : une seule passe produit les vingt rendements. Renvoyer le modèle sur sa propre prévision vingt fois de suite reviendrait à entraîner un modèle d'un jour et à lui demander une tâche pour laquelle il n'a pas été réglé ; les erreurs s'accumuleraient. Chaque horizon a sa propre échelle (`echelle_cible`), sinon l'horizon 20 dominerait la perte. À l'inférence, la sortie est multipliée par `vol_20` du dernier jour puis par `echelle_cible`.

Pas de jeton `<SOS>`. Ce jeton appartient aux décodeurs autoregressifs. Ici il n'y a pas de boucle de décodage : la tête `Dense(20)` produit le vecteur complet. L'état initial de la cellule LSTM est à zéro, comme Keras le fait par défaut. Le début de séquence est le premier exemple pour lequel les 252 séances de `drawdown_252` existent. Il n'y a pas de padding à gauche : des zéros artificiels apprendraient au réseau un régime qui n'existe pas.

Le pas est une séance de bourse. Les fenêtres glissent d'une séance, donc elles se chevauchent : 59 séances communes entre deux exemples voisins. Les 4 468 fenêtres d'entraînement ne sont donc pas 4 468 observations indépendantes, et les tests statistiques en tiennent compte.

## Variables

Dix-huit entrées, toutes calculées avec des observations jusqu'à `t` inclus.

| Variable | Formule | Rôle |
|---|---|---|
| `ret_1`, `ret_5`, `ret_20` | rendements log 1/5/20 séances | court terme et momentum |
| `vol_20`, `vol_60` | écart type mobile des rendements | grappes de volatilité |
| `garch_vol` | racine de la variance de prévision GARCH(1,1) pour `t+1` | régime lent de variance |
| `range_hl` | `(High - Low) / Close` | amplitude intrajournalière |
| `ret_oc` | `(Close - Open) / Open` | sens de la séance |
| `volume_z20` | z-score de `log(1 + Volume)` sur 20 | anomalies de participation |
| `rsi_14` | RSI de Wilder, 14 séances | surachat / survente |
| `macd_norm`, `macd_signal` | MACD et signal divisés par le cours | tendance sans échelle de prix |
| `bb_position` | `(C - MA20) / (2 * std20)` | position dans la bande de Bollinger |
| `drawdown_252` | `C / max(C sur 252) - 1` | distance au plus haut annuel |
| `nasdaq_ret_1` | rendement log du Nasdaq Composite | beta technologique |
| `spx_ret_1` | rendement du S&P 500 | beta de marché large |
| `vix_log` | `log(VIX)` | friction et peur |
| `tnx_delta_1` | variation quotidienne de `^TNX` | canal des taux |

Toutes les moyennes mobiles se terminent à `t`, jamais `center=True`. Le GARCH est ajusté par maximum de vraisemblance gaussien (trois départs, meilleur optimum) sur 2000-2018 uniquement, puis la récurrence est rejouée sur toute la série. Deux précisions qui ont compté :

- **Alignement.** La variance conditionnelle en `t` ne dépend que des rendements avant `t` ; la mise à jour avec le choc de `t` produit la variable livrée au modèle. Une première version qui incluait `r[t]` dans sa propre variance poussait `alpha` contre sa borne et donnait une persistance aberrante. L'estimation corrigée donne `alpha = 0,013`, `beta = 0,985`.
- **Persistance gonflée.** `alpha + beta = 0,998`, soit une demi-vie estimée d'environ 300 séances. Sur 19 ans traversés de ruptures de régime, ce chiffre est mécaniquement gonflé (Lamoureux et Lauderdale, 1990) : les changements de niveau de volatilité ressemblent à une mémoire très longue. La variable est gardée comme jauge lente de régime, en complément de `vol_20` et `vol_60`, pas comme une mesure physique.

Le `RobustScaler` (médiane et écart interquartile) est ajusté sur l'entraînement seul, puis appliqué aux autres périodes. Les valeurs sont ensuite bornées à plus ou moins 8 écarts robustes. Ce plafond est un garde-fou contre une entrée pathologique, pas une suppression des chocs.

Aucune donnée fondamentale : les résultats trimestriels sont publiés à des dates irrégulières et les bases gratuites les révisent, ce qui introduirait un risque de fuite par date de publication. Les gaps nocturnes de publication restent donc dans les erreurs — limite assumée, visible dans les dix pires erreurs du notebook 02.

## Découpage

| Période | Dates | Séances | Fenêtres | Rôle |
|---|---|---|---|---|
| Entraînement | 2000-01-01 au 2018-12-31 | 4 528 lignes | 4 468 | bulle internet, crise 2008, crise européenne, krach chinois de 2015 |
| Validation | 2019-01-02 au 2021-12-31 | 757 | 757 | covid, confinement porté par l'e-commerce, split 20:1 de juin 2020 |
| Test | 2022-01-03 à la dernière séance | 1 216 | 1 216 | effondrement tech de 2022, remontée des taux, rallye IA/AWS |

Le découpage est chronologique, sans mélange, et identique à celui des autres titres du projet : choisir les bornes titre par titre en regardant les résultats serait une fuite de protocole. Une fenêtre de validation peut regarder les soixante dernières séances de l'entraînement : ces cours étaient connus au moment de la décision. Ce qui ne traverse pas la frontière, ce sont les étiquettes, les paramètres du scaler et les paramètres du GARCH. Les plis glissants ajoutent un embargo de 20 séances pour éviter que l'étiquette du dernier jour d'entraînement recouvre le premier jour évalué.

## Architecture

Deux variantes comparées sur la validation, avec les mêmes callbacks et le même nombre maximal d'époques :

- simple : `Input(60,18) -> LSTM(64) -> Dropout(0.10) -> Dense(64, relu) -> Dropout(0.05) -> Dense(20)`
- empilée : `Input(60,18) -> LSTM(64, return_sequences=True) -> Dropout(0.10) -> LSTM(32) -> Dense(64, relu) -> Dropout(0.05) -> Dense(20)`

`return_sequences=True` est indispensable sur le premier LSTM de la variante empilée, sinon la deuxième couche ne reçoit que le dernier état. La variante retenue est celle qui minimise `val_loss`, avec une préférence pour la plus simple si l'écart est marginal. Bhandari et al. (2022) observent sur le S&P 500 qu'un LSTM à une couche bat des empilements plus profonds ; on vérifie sur nos données au lieu de reprendre le résultat.

| Réglage | Valeur | Justification |
|---|---|---|
| Perte | Huber, delta 1 | quadratique près de zéro, linéaire sur les chocs ; la kurtosis mesurée est de 16,1 |
| Optimiseur | Adam, lr 1e-3, `clipnorm=1.0` | évite une explosion de gradient sur mars 2020 |
| Batch | 64, `shuffle=False` | l'ordre du temps reste explicite |
| Arrêt | EarlyStopping patience 10, `restore_best_weights=True` | garde la meilleure époque validation, pas la dernière |
| Taux | ReduceLROnPlateau, facteur 0.5, patience 6 | descendre dans le minimum sans changer la structure |

Pas de LSTM bidirectionnel : lire la séquence à l'envers amènerait du futur dans une prévision causale. Pas d'attention, pas de CNN-LSTM, pas de grande recherche d'hyperparamètres : ces complexités se justifient seulement après qu'un petit modèle a été battu honnêtement.

Le modèle final est réentraîné sur toutes les fenêtres avec le nombre d'époques retenu par l'arrêt anticipé. Les métriques de test restent celles du modèle entraîné jusqu'en 2021 ; la prévision à 20 jours vient des poids réentraînés sur toute l'histoire. Les deux ne doivent pas être confondus, et le rapport le dit.

## Évaluation

Comparaison sur les mêmes dates, la même cible et les mêmes fenêtres :

- persistance : `P[t+h] = P[t]` ;
- moyenne des rendements de l'entraînement ;
- Ridge multi-sorties sur les fenêtres aplaties ;
- le LSTM.

Métriques en dollars sur le cours reconstruit : MAE, RMSE, MAPE, biais, direction du rendement cumulé à 20 jours, erreur par horizon. Test de Diebold-Mariano avec variance HAC sur 19 décalages pour tenir compte du chevauchement des erreurs à 20 jours. Résultats séparés en régime calme et turbulent, avec un seuil fixé au 75e centile du `vol_20` de l'entraînement. Deux plis glissants avec fenêtre d'apprentissage croissante pour regarder la dispersion, pas seulement la moyenne.

La persistance est la référence à battre. Sur une action qui monte en moyenne, répéter le cours actuel donne déjà une erreur faible et une courbe qui colle au réel. Un LSTM capable d'afficher une prévision spectaculaire sans battre cette référence n'a rien démontré.

## Résultats obtenus

Variante **simple** retenue (LSTM 64, une couche) : meilleure époque 5 sur la validation (Huber 0,3239), contre 0,3263 pour la variante empilée dès l'époque 1. Le choix se fait sur la validation ; le test n'est mesuré qu'une fois, avec ce modèle figé.

Test intact (2022 à la dernière séance, 1 216 origines), modèle Keras :

| Modèle | MAE USD | RMSE USD | MAPE % | Direction 20j |
|---|---:|---:|---:|---:|
| Persistance | 8,86 | 12,26 | 5,25 | 40,6 % |
| Moyenne d'entraînement | 8,83 | 12,37 | 5,25 | 59,4 % |
| Ridge | 10,60 | 14,79 | 6,42 | 55,1 % |
| **LSTM Keras** | **8,76** | **12,06** | **5,21** | **58,1 %** |

Test de Diebold-Mariano (variance HAC, 19 décalages) : contre la persistance, statistique −0,56, p = 0,57 — **pas de gain significatif** ; contre Ridge, statistique −4,07, p < 0,001. En régime calme (1 044 origines) la direction atteint 61,0 % avec une MAE de 8,86 USD ; en régime turbulent (172 origines, `vol_20` au-dessus du 75e centile d'entraînement) la MAE reste à 8,13 USD mais la direction tombe à 40,1 %. Les deux plis glissants donnent des MAE de 9,80 et 8,74 USD : dispersion réelle, pas de performance homogène. Les dix pires erreurs à 20 séances se concentrent en avril 2022 (chute des valeurs de croissance) et au printemps 2026.

Le même LSTM en PyTorch donne sur le même test une MAE de 8,83 USD, une direction de 59,4 %, un Diebold-Mariano contre la persistance à p = 0,95 (toujours non significatif) et contre Ridge à p = 0,0002. La carte d'occlusion y fait ressortir `macd_norm`, `ret_oc` et `vol_60`.

Prévision finale (modèle réentraîné sur toute l'histoire, origine 4 décembre 2026, cours 254,52 USD, `vol_20` = 0,0252) : 258,97 USD à 20 séances (rendement cumulé prédit +1,14 %), bande empirique 90 % de [201,68 ; 305,52] USD. La version PyTorch aboutit au même horizon à 260,00 USD ; l'écart maximal entre les deux trajectoires est de 3,59 USD (corrélation 0,80). Le détail jour par jour est dans `outputs/prediction_20_jours.csv` et `outputs/rapport_prediction_20_jours.md`.

Lecture honnête : sur ce protocole, le LSTM égale la persistance sans la battre significativement et bat nettement une régression linéaire. C'est le résultat observé ; il ne justifie ni un empilement de couches ni une recherche d'hyperparamètres jusqu'à faire apparaître un gain sur le test.

## Version PyTorch

Le notebook 03 reprend exactement les mêmes tenseurs, la même cible et les mêmes périodes. La boucle est écrite à la main : `HuberLoss(delta=1)`, Adam, `clip_grad_norm_`, copie du meilleur `state_dict`, scheduler `ReduceLROnPlateau`, évaluation sous `no_grad` et `eval()`. La classe `LSTMMultiSorties` calque la variante simple de Keras : LSTM 64, dropout, dense 64 ReLU, dropout, tête 20.

Deux raisons à cette duplication. Les deux frameworks n'ayant pas la même initialisation ni les mêmes détails numériques, des trajectoires proches montrent que le résultat vient des données. Surtout, l'application peut choisir son runtime sans réécrire le preprocessing. Les deux prévisions à 20 jours sont comparées dans le notebook 04, et leurs exports ONNX sont vérifiés séparément.

À la place du Grad-CAM des CNN, le notebook PyTorch contient une carte d'occlusion : on met une variable ou une séance à zéro dans la fenêtre et on mesure la variation de la somme des rendements prédits. Ça montre ce sur quoi le réseau s'appuie, pas pourquoi. Les variables étant corrélées, une faible variation ne prouve pas que l'information est inutile.

## Chocs et changements de régime

Trois dispositions prises avant l'entraînement :

1. les séances de mars 2020, de 2022 et des années 2000 restent dans les données sans écrêtage de la cible ; les écraser reviendrait à entraîner sur un marché qui n'a jamais existé ;
2. la perte Huber limite l'influence d'une poignée de jours extrêmes sur le gradient, sans effacer leur information ;
3. la volatilité GARCH, le VIX, le Nasdaq et la variation du taux à 10 ans donnent au réseau des signaux explicites de régime, en plus des rendements propres.

Le taux à 10 ans est entré parce que les chocs d'Amazon sont souvent des chocs de taux et de marché technologique : la baisse de 2022 se lit d'abord sur `^TNX` et le Nasdaq, pas sur l'histoire propre du titre. Limite connue : la corrélation contemporaine entre `tnx_delta_1` et AMZN est positive sur l'ensemble de la période (environ +0,13 dans le notebook 01), parce que les taux remontent aussi pendant les reprises ; le canal négatif de valorisation domine lors des chocs. La variable entre sans signe imposé.

Lu et Zhang (2026) proposent Gsigmoid-LSTM, où la volatilité GARCH module directement la porte d'oubli. C'est plus propre théoriquement que la fusion au niveau des variables, mais cela impose une cellule LSTM personnalisée, complique la sérialisation `.keras` et l'export ONNX, et ajoute un paramètre à régler. Version documentée, non retenue ici pour garder un paquet intégrable tel quel. Le notebook 02 le dit aussi.

Les bandes d'incertitude viennent des quantiles 5 % et 95 % de l'erreur cumulée observée sur validation et test, chaque erreur étant divisée par la volatilité de sa propre origine. À l'inférence, on multiplie par la volatilité `vol_20` du dernier jour. Sans cette normalisation, on collerait les erreurs de mars 2020 sur une prévision calme et on produirait une fourchette absurde. Elles mesurent la dispersion passée des erreurs, pas un risque futur, et sous-estiment un choc sans précédent.

## Prévision et rapport

`outputs/prediction_20_jours.csv` donne, pour chaque jour de 1 à 20, la date, le prix prédit et les deux bornes. `outputs/rapport_prediction_20_jours.md` reprend la trajectoire, les métriques hors échantillon et les limites. Les dates sont des jours ouvrés calculés par `pandas.bdate_range` : les jours fériés du Nasdaq ne sont pas retirés, c'est une approximation documentée.

Ce rapport est un exercice de prévision statistique. Il ne dit pas quoi acheter, ne simule pas de stratégie, ne compte ni frais ni spread, et n'intègre aucune actualité ni résultat trimestriel.

## Fichiers sauvegardés

`outputs/modele_final/` contient :

| Fichier | Rôle |
|---|---|
| `lstm_amzn.keras` | modèle complet, format Keras 3, pour reprise d'entraînement et inférence Python |
| `model.weights.h5` | poids seuls |
| `scaler.joblib` | RobustScaler ajusté sur l'entraînement, à ne jamais réajuster |
| `config.json` | ordre des 18 variables, échelles de cible, fenêtre, horizon, architecture, périodes |
| `metadata.json` | versions, empreintes SHA-256, métriques, origine des données, résultat de l'export ONNX |
| `lstm_amzn.onnx` | export pour une application hors Python, vérifié contre Keras |
| `model_summary.txt` | résumé des couches et nombre de paramètres |
| `README.md` | exemple de chargement et de prédiction |

`outputs/pytorch/` contient les équivalents PyTorch : `model.safetensors`, `model_state_dict.pt`, `lstm_amzn_torch.onnx` (avec son fichier compagnon `lstm_amzn_torch.onnx.data`, à livrer ensemble : l'exporteur récent externalise les poids), `config.json`, `metadata.json`, `README.md`, le rapport, les figures et `prediction_20_jours.csv`.

`outputs/` contient aussi `fenetres.npz`, `config_cible.json`, `split_manifest.csv`, `statistiques.json`, `metriques.json`, `journal_entrainement.csv`, `validation_glissante.csv`, `residus_predictions.npz`, les figures et le rapport.

## Intégration

Le contrat d'entrée est un tenseur `float32` de forme `(batch, 60, 18)`, avec les variables dans l'ordre exact de `config.json`. L'application doit calculer les indicateurs puis appliquer le scaler sauvegardé ; le modèle ne fait que transformer ce vecteur en vingt rendements mis à l'échelle. `application_exemple.py` montre un service FastAPI qui garde le modèle en mémoire et expose `/predict` et `/sante`.

L'ONNX a la même forme d'entrée que Keras. Contrairement aux CNN d'images du projet précédent, aucune transposition NHWC/NCHW n'est nécessaire : la dimension 60 est le temps et la dimension 18 les variables dans les deux formats.

Avant mise en production, vérifier : fraîcheur de la dernière séance, ordre des colonnes, scaler rechargé et non réajusté, SHA-256 du modèle conforme à `metadata.json`, élargissement de la bande si la volatilité sort de l'historique, réentraînement avec le même protocole chronologique, et absence de conseil en investissement dans l'interface.

## Pièges repérés, et ce qui a été fait

| Piège | Ce qui est fait ici |
|---|---|
| Split non corrigé lu comme un krach de 95 % | OHLC Yahoo déjà ajustés des splits ; continuité vérifiée autour du 8 juin 2020 |
| `adjclose` mélangé à `close` | Amazon n'a jamais versé de dividende, écart nul mesuré ; cible = `close` affiché |
| Normalisation ajustée sur toute la série | RobustScaler ajusté sur 2000-2018 seulement |
| Indicateur centré ou décalé vers l'avenir | tous les `rolling` se terminent à `t`, aucun `center=True` |
| Variance GARCH alignée sur le jour même | variance applicable à `t` causale ; variable = prévision pour `t+1` ; estimation multi-départs |
| Persistance GARCH lue comme une demi-vie physique | 0,998 documenté comme gonflée par les ruptures de régime (Lamoureux-Lauderdale) |
| Split aléatoire ou K-fold mélangé | blocs contigus dans l'ordre du temps, mêmes bornes que les autres titres |
| Cible lissée ou débruitée avant évaluation | cible brute, jamais filtrée ; le bruit est le vrai marché |
| Absence de référence naïve | persistance, moyenne et Ridge comparés systématiquement |
| Meilleur résultat sur N essais, sans distribution | deux variantes seulement, choix sur validation, dispersion des plis rapportée |
| Modèle d'un jour appelé 20 fois | tête multi-sorties directe, pas de boucle autoregressive |
| LSTM bidirectionnel | écarté explicitement |
| Prévision du niveau non stationnaire | prévision des rendements puis reconstruction |
| Fenêtres qui se chevauchent sans embargo | embargo de 20 séances dans la validation glissante |
| Données fondamentales jointes par date de publication | aucune donnée fondamentale utilisée ; contexte de marché uniquement |
| Gaps de résultats trimestriels invisibles pour le modèle | limite assumée et documentée ; erreurs extrêmes inspectées dans le notebook 02 |
| Signe imposé à la variable de taux | `tnx_delta_1` entrée sans signe a priori ; corrélation contemporaine positive expliquée |
| Chocs écrêtés ou supprimés | conservés, perte robuste à la place |
| Direction comparée au mauvais cours de départ | direction mesurée par rapport à `P[t]`, pas à `P[t+1]` |
| Rendements cumulés par horizon cumulés une seconde fois à la reconstruction | `exp(rendement_h)` direct, sans `cumsum` ; bug hérité du code XOM, corrigé et documenté ici |
| Export sauvegardé sans contrôle | parité Keras/ONNX et PyTorch/ONNX mesurée et inscrite dans `metadata.json` |
| Survie biaisée sur un univers d'actions | une seule entreprise, le biais ne s'applique pas ici ; il reviendrait sur un panier |

## Références

- Hochreiter et Schmidhuber, 1997, *Long Short-Term Memory* : les portes et l'état de cellule. [MIT Press](https://direct.mit.edu/neco/article/9/8/1735/6109/Long-Short-Term-Memory)
- Keras, *LSTM layer*, *ModelCheckpoint*, *EarlyStopping*, *Save and serialize* : formes d'entrée, `return_sequences`, callbacks, formats `.keras`. [keras.io](https://keras.io/api/layers/recurrent_layers/lstm/)
- Bhandari et al., 2022 : LSTM une couche contre piles profondes sur l'indice S&P 500, avec indicateurs techniques et macroéconomiques.
- Lamoureux et Lauderdale, 1990 : les ruptures de régime gonflent la persistance GARCH estimée.
- Bollerslev, Chou et Kroner, 1992 : usage des indicateurs externes dans les modèles de volatilité.
- Sitaula et Opitz, 2026, *A Methodologically Rigorous Benchmark of Linear Regression, RNN, and LSTM for S&P 500 Forecasting* : trois sources d'inflation des résultats : cible débruitée, absence de persistance, meilleur essai sur N. [arXiv:2611.27978](https://arxiv.org/abs/2611.27978)
- Lu et Zhang, 2026, *Learning volatility-adaptive forgetting via GARCH-modulated LSTM* : modulation de la porte d'oubli par la volatilité GARCH. [arXiv:2610.24386](https://arxiv.org/abs/2610.24386)
- Engle 1982, Bollerslev 1986 : GARCH(1,1) et variance conditionnelle.
- Diebold et Mariano, 1995 : test de différence de perte entre prévisions, avec variance HAC.
- Hyndman et Athanasopoulos, *Forecasting: Principles and Practice* : splits chronologiques, validation glissante, références naïves. [otexts](https://otexts.com/fpp3/)
- Bergmeir, Hyndman et Koo, 2018 : validation time-series et fuite d'information.
- Yahoo Finance, endpoint `chart` : OHLC ajustés des splits, `adjclose` ajusté des dividendes. [documentation](https://help.yahoo.com/kb/SLN2311.html)
- Guide *Stock Price Prediction with LSTM: A Leak-Free Python Tutorial* : liste de contrôle des fuites, périodes chevauchantes, coûts de transaction. [TechYorker](https://techyorker.com/stock-price-prediction-with-lstm-a-leak-free-python-tutorial-and-evaluation-guide)

## Ce que ce travail ne prouve pas

Un résultat correct sur le test ne montre pas que le réseau comprend pourquoi AMZN bouge, ni que la relation apprise est causale. Il ne garantit pas qu'une erreur plus faible se transforme en rendement après frais, spread et glissement. Il ne survit pas automatiquement à un autre fournisseur de données, à une autre période ou à un régime que l'entraînement n'a pas connu — Amazon a changé de nature plusieurs fois entre 2000 et 2026 (librairie, place de marché, AWS), et aucun découpage ne rend ces régimes identiques.

La conclusion la plus honnête est plus modeste : le LSTM est une base de modélisation séquentielle, évaluée ici avec un protocole qui évite les fuites et compare aux références simples. Si la persistance gagne, il faut le dire et garder la persistance.
