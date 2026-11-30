"""Rend src/ importable depuis tests/ sans installer le paquet.

Sans ce fichier, `from beam_fem import f1` echoue depuis tests/ : pytest ajoute
le dossier du test au sys.path, pas src/. C'est la panne qui fait croire que le
code est casse alors que c'est l'import.
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
