"""Vérifier les données, les dates de validation et l'accord entre R et Python."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fonctions import lire


def verifier():
    train, test = lire('train.csv'), lire('test.csv')
    assert len(train) == 153 and len(test) == 39
    assert train.index[-1] < test.index[0]
    cv = pd.read_csv('results/validation_predictions_python.csv')
    assert (cv['fit_end'] < cv['Date']).all()
    assert cv['Date'].max() == '2022-09' and len(cv) == 7 * 57
    df = lire('telecom_monthly.csv')
    retard = lire('results/forecast_lagged_data.csv')
    colonnes = ['SP500_ret', 'dUS10Y', 'dVIX']
    np.testing.assert_allclose(retard[colonnes], df[colonnes].iloc[:-1])
    np.testing.assert_allclose(retard['VZ_ret'], df['VZ_ret'].iloc[1:])

    comparaisons = [
        ('validation', ['model'], ['MAE', 'RMSE', 'R2']),
        ('test_metrics', ['model'], ['MAE', 'RMSE', 'R2']),
        ('predictions_all', ['model', 'Date'], ['observed', 'predicted']),
        ('coefficients', ['model', 'term'], ['coef', 'std_error', 'p_value', 'ci_low', 'ci_high']),
        ('predictions_selected', ['Date'], ['observed', 'predicted', 'pi_low', 'pi_high']),
    ]
    ecarts = {}
    for nom, index, colonnes in comparaisons:
        py = pd.read_csv(f'results/{nom}_python.csv').set_index(index).sort_index()
        r = pd.read_csv(f'results/{nom}_R.csv').set_index(index).sort_index()
        assert py.index.equals(r.index), f'Observations différentes : {nom}'
        np.testing.assert_allclose(py[colonnes], r[colonnes], atol=1e-9, rtol=1e-10)
        ecarts[nom] = float(np.max(np.abs(py[colonnes].values - r[colonnes].values)))
    selection = json.loads(Path('results/selection.json').read_text())
    assert selection['selected'] == pd.read_csv('results/selection_R.csv')['selected'].iloc[0]
    assert not selection['test_used_for_selection']
    diagnostic = json.loads(Path('results/diagnostics.json').read_text())
    for nom, valeur in pd.read_csv('results/diagnostics_R.csv').iloc[0].items():
        np.testing.assert_allclose(diagnostic[nom], valeur, atol=1e-8, rtol=1e-9)
    bilan = {'passed': True, 'selected_both': selection['selected'],
             'maximum_absolute_differences': ecarts, 'max_absolute_difference': max(ecarts.values())}
    Path('results/comparison_R_python.json').write_text(json.dumps(bilan, indent=2), encoding='utf-8')
    print(f'Vérifications réussies ; écart maximal R/Python : {max(ecarts.values()):.2g}')


if __name__ == '__main__':
    verifier()
