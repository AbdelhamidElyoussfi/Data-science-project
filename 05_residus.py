"""Diagnostics du modèle retenu et graphiques des prédictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import shapiro
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from fonctions import lire, modeles, ajuster

train = lire('train.csv')
retenu = json.loads(Path('results/selection.json').read_text())['selected']
colonnes = modeles[retenu]
m = ajuster(train, colonnes)
res = m.resid

bp = het_breuschpagan(res, m.model.exog)
lb = acorr_ljungbox(res, lags=[6, 12], return_df=True)
arch = het_arch(res, nlags=6, ddof=len(colonnes) + 1)
jb = jarque_bera(res)
sw = shapiro(res)
vif = {col: float(variance_inflation_factor(m.model.exog, i + 1)) for i, col in enumerate(colonnes)}
cook = pd.Series(m.get_influence().cooks_distance[0], index=train.index)
pred = pd.read_csv('results/predictions_selected_python.csv')
couvert = (pred['observed'] >= pred['pi_low']) & (pred['observed'] <= pred['pi_high'])
diagnostic = {
    'BP_stat': float(bp[0]), 'BP_p': float(bp[1]), 'DW_stat': float(durbin_watson(res)),
    'LB6_stat': float(lb.loc[6, 'lb_stat']), 'LB6_p': float(lb.loc[6, 'lb_pvalue']),
    'LB12_stat': float(lb.loc[12, 'lb_stat']), 'LB12_p': float(lb.loc[12, 'lb_pvalue']),
    'ARCH6_stat': float(arch[0]), 'ARCH6_p': float(arch[1]),
    'JB_stat': float(jb[0]), 'JB_p': float(jb[1]), 'Shapiro_stat': float(sw.statistic),
    'Shapiro_p': float(sw.pvalue), 'VIF': vif,
    'largest_cook_date': str(cook.idxmax()), 'largest_cook': float(cook.max()),
    'cook_flagged_n': int((cook > 4 / len(train)).sum()),
    'prediction_coverage_pct': float(couvert.mean() * 100),
    'prediction_width_mean': float((pred['pi_high'] - pred['pi_low']).mean()),
}
Path('results/diagnostics.json').write_text(json.dumps(diagnostic, indent=2), encoding='utf-8')

# Erreurs standard robustes : même équation, incertitude des coefficients réévaluée.
hac = m.get_robustcov_results(cov_type='HAC', maxlags=3, use_correction=True, use_t=True)
ci = hac.conf_int()
pd.DataFrame({'term': m.params.index, 'coef': m.params.values, 'std_error': m.bse.values,
    'p_value': m.pvalues.values, 'hac_std_error': hac.bse, 'hac_p_value': hac.pvalues,
    'hac_ci_low': ci[:, 0], 'hac_ci_high': ci[:, 1]}).to_csv('results/coefficients_robust_python.csv', index=False)

fig, axes = plt.subplots(2, 2, figsize=(10, 5.8))
axes[0, 0].scatter(m.fittedvalues, res, s=13, alpha=0.7)
axes[0, 0].axhline(0, color='firebrick', linewidth=0.8)
axes[0, 0].set(xlabel='Valeurs ajustées (%)', ylabel='Résidus (%)', title='Résidus contre valeurs ajustées')
sm.qqplot(res, line='s', ax=axes[0, 1], markersize=3)
axes[0, 1].set(title='Q-Q normal', xlabel='Quantiles théoriques', ylabel='Quantiles observés')
axes[1, 0].hist(res, bins=18, color='#24658b', edgecolor='white')
axes[1, 0].set(title='Distribution des résidus', xlabel='Résidus (%)', ylabel='Nombre de mois')
axes[1, 1].plot(pd.PeriodIndex(train.index, freq='M').to_timestamp(), res, linewidth=0.8)
axes[1, 1].axhline(0, color='firebrick', linewidth=0.8)
axes[1, 1].set(title='Résidus dans le temps', ylabel='Résidus (%)')
fig.tight_layout()
fig.savefig('figures/residus_apprentissage.png', dpi=180)
plt.close(fig)

dates = pd.PeriodIndex(pred['Date'], freq='M').to_timestamp()
fig, axes = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={'width_ratios': [1, 1.6]})
axes[0].scatter(pred['predicted'], pred['observed'], s=20, color='#24658b')
lim = [-12, 16]
axes[0].plot(lim, lim, color='firebrick', linewidth=0.8)
axes[0].set(xlabel='Prédit (%)', ylabel='Observé (%)', title='Prédit contre observé (test)')
axes[1].fill_between(dates, pred['pi_low'], pred['pi_high'], alpha=0.15, label='Intervalle prédictif à 95 %')
axes[1].plot(dates, pred['observed'], linewidth=1, label='Observé')
axes[1].plot(dates, pred['predicted'], linewidth=1, label='Prédit')
axes[1].set(ylabel='Rendement VZ (%)', title='Test : octobre 2022 - décembre 2025')
axes[1].tick_params(axis='x', rotation=25)
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig('figures/predit_vs_observe_test.png', dpi=180)
plt.close(fig)
print('Diagnostics :', diagnostic)
