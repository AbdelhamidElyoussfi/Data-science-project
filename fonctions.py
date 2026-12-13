"""Quelques éléments communs aux six scripts."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Les sept sous-ensembles possibles des trois variables explicatives.
modeles = {
    'sp500': ['SP500_ret'],
    'rate': ['dUS10Y'],
    'vix': ['dVIX'],
    'sp500_rate': ['SP500_ret', 'dUS10Y'],
    'sp500_vix': ['SP500_ret', 'dVIX'],
    'rate_vix': ['dUS10Y', 'dVIX'],
    'full': ['SP500_ret', 'dUS10Y', 'dVIX'],
}


def lire(fichier):
    return pd.read_csv(fichier, index_col='Date')


def matrice(donnees, colonnes):
    return sm.add_constant(donnees[colonnes], has_constant='add')


def ajuster(donnees, colonnes):
    return sm.OLS(donnees['VZ_ret'], matrice(donnees, colonnes), missing='raise').fit()


def metriques(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    assert y.ndim == 1 and y.shape == prediction.shape, 'Dimensions incompatibles'
    erreur = y - prediction
    return {
        'MAE': float(np.mean(np.abs(erreur))),
        'RMSE': float(np.sqrt(np.mean(erreur ** 2))),
        'R2': float(1 - np.sum(erreur ** 2) / np.sum((y - y.mean()) ** 2)),
    }
