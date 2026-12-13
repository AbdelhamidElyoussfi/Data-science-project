"""Vérification des données et calcul des variations mensuelles."""
from pathlib import Path
import numpy as np
import pandas as pd

Path('results').mkdir(exist_ok=True)
prix = pd.read_csv('data/prix_mensuels.csv', index_col='Date', parse_dates=True)
prix.index = prix.index.to_period('M')

# Arrêter l'analyse si une observation manque : pas de remplissage automatique.
assert list(prix.columns) == ['VZ', 'SP500', 'US10Y', 'VIX'], 'Colonnes inattendues'
assert prix.index.is_unique, 'Mois dupliqués'
assert prix.index.is_monotonic_increasing, 'Dates mal ordonnées'
assert prix.index.equals(pd.period_range('2009-12', '2025-12', freq='M', name='Date')), 'Mois manquant'
assert np.isfinite(prix.values).all(), 'Valeur manquante ou infinie'
assert (prix[['VZ', 'SP500', 'VIX']] > 0).all().all(), 'Prix non positif'

df = pd.DataFrame({
    'VZ_ret': prix['VZ'].pct_change(fill_method=None) * 100,
    'SP500_ret': prix['SP500'].pct_change(fill_method=None) * 100,
    'dUS10Y': prix['US10Y'].diff(),
    'dVIX': prix['VIX'].diff(),
}).iloc[1:]
assert len(df) == 192 and np.isfinite(df.values).all()
df.to_csv('telecom_monthly.csv')

print('Données vérifiées : 192 mois, aucune valeur manquante.')
