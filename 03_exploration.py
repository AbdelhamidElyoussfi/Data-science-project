"""Statistiques et graphiques sur l'apprentissage uniquement."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fonctions import lire

Path('figures').mkdir(exist_ok=True)
train = lire('train.csv')
train.describe().to_csv('results/descriptive_train.csv')
train.corr().to_csv('results/correlations_train.csv')
print(train.describe().round(3))
print(train.corr().round(3))

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, col in zip(axes, ['SP500_ret', 'dUS10Y', 'dVIX']):
    ax.scatter(train[col], train['VZ_ret'], s=13, alpha=0.7, color='#24658b')
    ax.set(xlabel=col, ylabel='Rendement VZ (%)')
fig.tight_layout()
fig.savefig('figures/nuages_points.png', dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 3), gridspec_kw={'width_ratios': [2, 1]})
dates = pd.PeriodIndex(train.index, freq='M').to_timestamp()
axes[0].plot(dates, train['VZ_ret'], linewidth=0.9, color='#24658b')
axes[0].axhline(0, color='gray', linewidth=0.6)
axes[0].set(title='Apprentissage : janvier 2010 - septembre 2022', ylabel='Rendement VZ (%)')
axes[1].hist(train['VZ_ret'], bins=18, color='#24658b', edgecolor='white')
axes[1].set(title='Distribution', xlabel='Rendement VZ (%)', ylabel='Nombre de mois')
fig.tight_layout()
fig.savefig('figures/exploration.png', dpi=180)
plt.close(fig)
