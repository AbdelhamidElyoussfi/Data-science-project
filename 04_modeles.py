"""Sélection interne, puis évaluation des modèles sur les 39 mois de test."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fonctions import lire, modeles, ajuster, matrice, metriques

train = lire('train.csv')
test = lire('test.csv')
assert len(train) == 153 and train.index[-1] == '2022-09'

# Validation interne : commencer avec 96 mois, puis avancer d'un mois.
# Les coefficients sont estimés sur le passé ; X du mois courant est utilisé.
validation, predictions_cv = [], []
for nom, colonnes in modeles.items():
    observe, predit = [], []
    for t in range(96, len(train)):
        historique = train.iloc[:t]
        mois = train.iloc[[t]]
        m = ajuster(historique, colonnes)
        p = float(m.predict(matrice(mois, colonnes)).iloc[0])
        observe.append(float(mois['VZ_ret'].iloc[0]))
        predit.append(p)
        predictions_cv.append([nom, mois.index[0], historique.index[-1], observe[-1], p])
    validation.append({'model': nom, 'p': len(colonnes), **metriques(observe, predit)})

validation = pd.DataFrame(validation).sort_values(['RMSE', 'p', 'model'])
retenu = validation.iloc[0]['model']
validation.to_csv('results/validation_python.csv', index=False)
pd.DataFrame(predictions_cv, columns=['model', 'Date', 'fit_end', 'observed', 'predicted']).to_csv(
    'results/validation_predictions_python.csv', index=False)
Path('results/selection.json').write_text(json.dumps({
    'selected': retenu, 'features': modeles[retenu], 'cv_n': 57,
    'cv_first': '2018-01', 'cv_last': '2022-09', 'test_used_for_selection': False,
}, indent=2), encoding='utf-8')

# Réestimer sur les 153 mois, après avoir choisi les variables.
resultats, predictions, coefficients = [], [], []
for nom, colonnes in modeles.items():
    m = ajuster(train, colonnes)
    p = m.predict(matrice(test, colonnes))
    resultats.append({'model': nom, 'p': len(colonnes), 'train_R2': m.rsquared,
                     'train_adj_R2': m.rsquared_adj, **metriques(test['VZ_ret'], p)})
    predictions.append(pd.DataFrame({'Date': test.index, 'model': nom,
                                    'observed': test['VZ_ret'].values, 'predicted': p.values}))
    ci = m.conf_int()
    coefficients.append(pd.DataFrame({'model': nom, 'term': m.params.index, 'coef': m.params.values,
        'std_error': m.bse.values, 'p_value': m.pvalues.values,
        'ci_low': ci[0].values, 'ci_high': ci[1].values}))
    if nom == retenu:
        pi = m.get_prediction(matrice(test, colonnes)).summary_frame(alpha=0.05)
        pd.DataFrame({'Date': test.index, 'observed': test['VZ_ret'].values,
            'predicted': p.values, 'pi_low': pi['obs_ci_lower'].values,
            'pi_high': pi['obs_ci_upper'].values}).to_csv('results/predictions_selected_python.csv', index=False)
        resume = {'model': retenu, 'n': 153, 'p': len(colonnes), 'R2': m.rsquared,
            'adj_R2': m.rsquared_adj, 'F': float(m.fvalue), 'F_p': float(m.f_pvalue),
            'residual_se': float(np.sqrt(m.mse_resid)), 'residual_df': int(m.df_resid)}
        Path('results/fit_summary.json').write_text(json.dumps(resume, indent=2), encoding='utf-8')

for nom, valeur in [('mean', train['VZ_ret'].mean()), ('zero', 0.0)]:
    p = np.repeat(valeur, len(test))
    resultats.append({'model': nom, 'p': 0, **metriques(test['VZ_ret'], p)})
    predictions.append(pd.DataFrame({'Date': test.index, 'model': nom,
                                    'observed': test['VZ_ret'].values, 'predicted': p}))

resultats = pd.DataFrame(resultats)
rmse_naif = resultats.loc[resultats['model'] == 'mean', 'RMSE'].iloc[0]
resultats['gain_rmse_pct'] = 100 * (1 - resultats['RMSE'] / rmse_naif)
resultats.to_csv('results/test_metrics_python.csv', index=False)
pd.concat(predictions).to_csv('results/predictions_all_python.csv', index=False)
pd.concat(coefficients).to_csv('results/coefficients_python.csv', index=False)
print('Modèle retenu par validation interne :', retenu)
print(validation.round(3).to_string(index=False))
print(resultats[['model', 'MAE', 'RMSE', 'R2']].round(3).to_string(index=False))
