"""Découpage chronologique, identique pour R et Python."""
from fonctions import lire

df = lire('telecom_monthly.csv')
train = df.loc[:'2022-09']
test = df.loc['2022-10':]
assert len(train) == 153 and len(test) == 39
assert train.index[-1] < test.index[0]
train.to_csv('train.csv')
test.to_csv('test.csv')
print('Apprentissage :', train.index[0], 'à', train.index[-1], '-', len(train), 'mois')
print('Test :', test.index[0], 'à', test.index[-1], '-', len(test), 'mois')
