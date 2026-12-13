"""Lancer l'analyse Python et R, puis comparer les résultats."""
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

racine = Path(__file__).resolve().parent
os.chdir(racine)
sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'telecom_matplotlib'))
for nom in ['01_preparation.py', '02_split.py', '03_exploration.py',
            '04_modeles.py', '05_residus.py', '06_validation_temporelle.py']:
    print('\n' + nom, flush=True)
    runpy.run_path(nom, run_name='__main__')

rscript = shutil.which('Rscript')
if not rscript:
    trouves = sorted(Path('C:/Program Files/R').glob('R-*/bin/Rscript.exe'))
    if not trouves:
        raise FileNotFoundError('Installer R et ajouter Rscript au PATH.')
    rscript = str(trouves[-1])
subprocess.run([rscript, 'analyse_R.R'], check=True, env=dict(os.environ, LANG='C', LC_ALL='C'))
from compare_implementations import verifier
verifier()
