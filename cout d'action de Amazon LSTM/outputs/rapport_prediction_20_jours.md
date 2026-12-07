# Rapport de prévision : AMZN sur 20 séances

Données Yahoo Finance, cours de clôture affiché, NASDAQ, USD.
Prévision établie le 2026-12-05 à partir de la séance du 2026-12-04, cours de départ 254.52 USD.
Volatilité 20 séances à l'origine : 0.0252. La cible du réseau est divisée par cette grandeur.

## Trajectoire

| Jour | Date | Prévision USD | Borne basse 90 % | Borne haute 90 % | Rendement cumulé |
|---:|---|---:|---:|---:|---:|
| 1 | 2026-12-07 | 254.36 | 243.29 | 265.32 | +0.01 % |
| 2 | 2026-12-08 | 255.67 | 239.76 | 271.93 | +0.41 % |
| 3 | 2026-12-09 | 255.27 | 236.25 | 275.56 | +0.29 % |
| 4 | 2026-12-10 | 255.37 | 231.97 | 277.39 | +0.25 % |
| 5 | 2026-12-11 | 256.06 | 229.70 | 281.49 | +0.46 % |
| 6 | 2026-12-14 | 256.75 | 228.09 | 284.58 | +0.80 % |
| 7 | 2026-12-15 | 256.17 | 224.56 | 285.86 | +0.49 % |
| 8 | 2026-12-16 | 255.70 | 220.85 | 287.85 | +0.19 % |
| 9 | 2026-12-17 | 255.77 | 219.39 | 289.22 | +0.20 % |
| 10 | 2026-12-18 | 256.15 | 218.45 | 291.04 | +1.01 % |
| 11 | 2026-12-21 | 256.00 | 215.98 | 293.51 | +0.57 % |
| 12 | 2026-12-22 | 257.61 | 214.85 | 296.09 | +0.93 % |
| 13 | 2026-12-23 | 256.61 | 212.72 | 297.52 | +0.10 % |
| 14 | 2026-12-24 | 256.39 | 211.10 | 298.30 | +0.42 % |
| 15 | 2026-12-25 | 259.92 | 211.64 | 302.73 | +1.76 % |
| 16 | 2026-12-28 | 259.68 | 208.41 | 301.87 | +1.74 % |
| 17 | 2026-12-29 | 261.30 | 209.23 | 304.87 | +2.15 % |
| 18 | 2026-12-30 | 259.42 | 205.75 | 303.80 | +0.89 % |
| 19 | 2026-12-31 | 257.60 | 202.66 | 302.11 | +0.81 % |
| 20 | 2027-01-01 | 258.97 | 201.68 | 305.52 | +1.14 % |

## Résultat hors échantillon, modèle entraîné jusqu'en 2021

| Modèle | MAE USD | RMSE USD | MAPE % | Direction à 20 jours |
|---|---:|---:|---:|---:|
| persistence | 8.86 | 12.26 | 5.25 | 40.6 % |
| moyenne_entrainement | 8.83 | 12.37 | 5.25 | 59.4 % |
| ridge | 10.60 | 14.79 | 6.42 | 55.1 % |
| lstm | 8.76 | 12.06 | 5.21 | 58.1 % |

Les chiffres ci-dessus viennent du modèle réglé sur la validation et mesuré une fois sur 2022-2026.
La trajectoire du premier tableau vient du modèle réentraîné sur toute l'histoire avec les mêmes réglages.
Ce ne sont donc pas les mêmes poids, et il ne faut pas lire les métriques comme une évaluation de la trajectoire future.
Sur les rendements quotidiens, l'écart avec la persistance est faible. C'est le résultat observé, pas un défaut d'affichage.

## Ce que la bande veut dire

Les bornes viennent des quantiles 5 % et 95 % des erreurs sur le rendement cumulé à chaque horizon, divisées par la volatilité de leur origine, observées sur 1973 origines de validation et de test, puis multipliées par la volatilité du 2026-12-04.
Elles décrivent la dispersion passée des erreurs, pas un risque futur, et ne tiennent pas compte d'un choc sans précédent.
Les dates sont des jours ouvrés, pas le calendrier exact de la NASDAQ : les jours fériés ne sont pas retirés.

## Limites

- Un cours est approximativement une marche aléatoire. Prévoir le niveau à 20 jours reste incertain.
- Aucune donnée de news, de résultats trimestriels ou de positionnement n'entre dans le modèle.
- Les résultats trimestriels d'Amazon provoquent des gaps nocturnes que le modèle ne voit pas venir : aucun calendrier de publication n'entre dans les variables.
- Le modèle ne dit pas quoi acheter. Il n'y a ici ni coût de transaction, ni spread, ni taille de position.
- Ce rapport est un travail de prévision statistique, pas un conseil en investissement.
