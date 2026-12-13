"""Réestimation mensuelle, vraie prévision à un mois et incertitude du gain."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fonctions import lire, modeles, ajuster, matrice, metriques

df = lire('telecom_monthly.csv')
retenu = json.loads(Path('results/selection.json').read_text())['selected']

# La spécification est fixée en septembre 2022 ; seuls les coefficients évoluent.
lignes = []
for nom in [retenu, 'full', 'vix', 'mean']:
    predictions = []
    for t in range(153, len(df)):
        train, mois = df.iloc[:t], df.iloc[[t]]
        if nom == 'mean':
            p = train['VZ_ret'].mean()
        else:
            m = ajuster(train, modeles[nom])
            p = m.predict(matrice(mois, modeles[nom])).iloc[0]
        predictions.append(p)
    lignes.append({'model': nom, **metriques(df['VZ_ret'].iloc[153:], predictions)})
pd.DataFrame(lignes).to_csv('results/rolling_test_python.csv', index=False)

# Prévoir le rendement du mois t avec les seules variables connues à t-1.
# On garde les mêmes variables ; ce contrôle ne sert pas à choisir un autre modèle.
retarde = df.copy()
variables = ['SP500_ret', 'dUS10Y', 'dVIX']
retarde[variables] = df[variables].shift(1)
retarde = retarde.iloc[1:]
retarde.to_csv('results/forecast_lagged_data.csv')
train, test = retarde.loc[:'2022-09'], retarde.loc['2022-10':]
lignes = []
for nom in [retenu, 'full', 'mean']:
    if nom == 'mean':
        p = np.repeat(train['VZ_ret'].mean(), len(test))
    else:
        m = ajuster(train, modeles[nom])
        p = m.predict(matrice(test, modeles[nom]))
    lignes.append({'model': nom, 'n_train': len(train), **metriques(test['VZ_ret'], p)})
pd.DataFrame(lignes).to_csv('results/forecast_metrics_python.csv', index=False)

# Bootstrap apparié par blocs de trois mois, pour conserver une dépendance courte.
# Le modèle reste fixé : cet intervalle n'inclut pas l'incertitude de sélection.
pred = pd.read_csv('results/predictions_all_python.csv')
large = pred.pivot(index='Date', columns='model', values='predicted')
y = pred.drop_duplicates('Date').set_index('Date').loc[large.index, 'observed'].values
e_nouveau = (y - large[retenu].values) ** 2
incertitude = {}
for reference in ['mean', 'full', 'vix']:
    rng = np.random.default_rng(20261211)
    e_reference = (y - large[reference].values) ** 2
    gains = []
    for _ in range(10000):
        debuts = rng.integers(0, len(y), size=13)
        indices = np.concatenate([np.arange(d, d + 3) % len(y) for d in debuts])[:len(y)]
        gains.append(np.sqrt(e_reference[indices].mean()) - np.sqrt(e_nouveau[indices].mean()))
    incertitude[reference] = {
        'delta_RMSE': float(np.sqrt(e_reference.mean()) - np.sqrt(e_nouveau.mean())),
        'ci_low': float(np.quantile(gains, 0.025)), 'ci_high': float(np.quantile(gains, 0.975)),
        'repeats': 10000, 'block_months': 3, 'seed': 20261211,
    }
Path('results/uncertainty.json').write_text(json.dumps(incertitude, indent=2), encoding='utf-8')
print('Prévision à un mois :')
print(pd.DataFrame(lignes).round(3).to_string(index=False))
