"""Configuration de la session de tests.

pytest execute ce fichier AVANT de collecter les tests, et il le cherche en
remontant depuis le dossier des tests. C'est donc l'endroit ou l'on rend
src/ importable : sans cela, `import beam_fem` echoue, parce que pytest met
le dossier racine dans sys.path mais pas src/.

Les fixtures declarees ici sont visibles par tous les fichiers de tests du
dossier, sans import. C'est la seule magie de pytest a connaitre.
"""

import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))


@pytest.fixture(scope="session")
def nominal():
    """Jeu de parametres nominal du plan d'experience (centre du domaine D_0).

    scope="session" : construit une seule fois pour toute la session de tests.
    Un dict est immuable en pratique ici car aucun test ne le modifie ; si un
    test devait le modifier, il faudrait scope="function" pour que chaque test
    reparte d'une copie propre.
    """
    return {"t_mm": 3.0, "E_GPa": 71.0, "m_p": 0.0}
