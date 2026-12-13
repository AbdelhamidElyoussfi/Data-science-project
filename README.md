# Projet 1 - Rendement mensuel de Verizon

Ce projet compare des régressions linéaires simples et multiples pour estimer le rendement mensuel de Verizon à partir du marché, des taux d'intérêt et du VIX. Il utilise 192 observations mensuelles de janvier 2010 à décembre 2025.

## Contenu du dossier

- `rapport_data_vf.pdf` : rapport final de 12 pages.
- `data/prix_mensuels.csv` : données sources.
- `01_preparation.py` à `06_validation_temporelle.py` : étapes de l'analyse Python, dans l'ordre.
- `fonctions.py` : fonctions partagées par les scripts Python.
- `analyse_R.R` : analyse réalisée dans R sur les mêmes observations.
- `compare_implementations.py` : comparaison des résultats R et Python.
- `run_project.py` : lancement de l'ensemble de l'analyse.
- `figures/` et `results/` : graphiques et résultats chiffrés.

## Exécution

Depuis ce dossier, avec Python et R installés :

```powershell
python -m pip install -r requirements.txt
python run_project.py
```

Les scripts peuvent aussi être exécutés séparément, dans l'ordre de leur numérotation. `Rscript` doit être accessible dans le PATH ou installé dans `C:/Program Files/R` sous Windows.

## Lecture des résultats

Les 153 premiers mois servent à l'apprentissage et les 39 derniers au test. Le choix du modèle repose sur une validation chronologique à l'intérieur de l'apprentissage.

Le modèle retenu utilise les variations du taux à dix ans et du VIX. Sur le test, sa MAE est de 3,757 points de pourcentage, sa RMSE de 4,983 et son R² de 0,189.

Ces résultats concernent une estimation avec les variables du même mois. Le contrôle utilisant les variables du mois précédent évalue séparément la prévision à un mois. Le rapport explique cette distinction et les limites des modèles.
