"""Controle de mutation : un test qui ne tombe jamais ne teste rien.

On introduit une a une des erreurs realistes dans src/beam_fem.py, on
relance pytest, et on note quels tests passent au rouge. Un test qui reste
vert sous TOUTES les mutations est decoratif.

    python mutation.py
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent

MUTATIONS = [
    ("signe-Ke",
     "un signe inverse dans la matrice de raideur elementaire",
     "[6.0 * ell, 4.0 * ell ** 2, -6.0 * ell, 2.0 * ell ** 2],",
     "[6.0 * ell, 4.0 * ell ** 2, 6.0 * ell, 2.0 * ell ** 2],"),
    ("facteur-inertie",
     "moment d'inertie en b t^3 / 6 au lieu de b t^3 / 12",
     "I = B_BEAM * t ** 3 / 12.0",
     "I = B_BEAM * t ** 3 / 6.0"),
    ("masse-coherente",
     "coefficient 410 au lieu de 420 dans la matrice de masse",
     "(rhoA * ell / 420.0)",
     "(rhoA * ell / 410.0)"),
    ("raideur-mauvais-ddl",
     "k_theta ajoute au ddl de deplacement au lieu du ddl de rotation",
     "Kr[0, 0] += k_theta",
     "Kr[1, 1] += k_theta"),
    ("oubli-deux-pi",
     "pulsation rendue telle quelle, sans division par 2 pi",
     "f = np.sqrt(lam) / (2.0 * np.pi)",
     "f = np.sqrt(lam)"),
    ("masse-volumique",
     "masse volumique de l'acier au lieu de l'aluminium",
     "RHO = 2780.0",
     "RHO = 7800.0"),
    ("assemblage-decale",
     "table de connectivite decalee d'un ddl : les elements ne partagent plus",
     "idx = np.array([2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3])",
     "idx = np.array([2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]) if e == 0 "
     "else np.array([2 * e + 1, 2 * e, 2 * e + 2, 2 * e + 3])"),
]


def tests_rouges(dossier):
    """Lance pytest dans `dossier` et retourne la liste des tests en echec."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--no-header", "-p", "no:cacheprovider"],
        cwd=dossier, capture_output=True, text=True,
    )
    echecs = sorted(set(re.findall(r"^FAILED (tests/test_fem\.py::\S+)", proc.stdout, re.M)))
    if not echecs:
        echecs = sorted(set(re.findall(r"^(tests/test_fem\.py::\S+) FAILED", proc.stdout, re.M)))
    return echecs, proc.returncode


def main():
    resultats = []
    for nom, description, avant, apres in MUTATIONS:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copytree(RACINE / "src", tmp / "src")
            shutil.copytree(RACINE / "tests", tmp / "tests")
            cible = tmp / "src" / "beam_fem.py"
            texte = cible.read_text()
            if avant not in texte:
                raise SystemExit(f"mutation {nom} : motif introuvable")
            cible.write_text(texte.replace(avant, apres, 1))
            echecs, code = tests_rouges(tmp)
            resultats.append({
                "nom": nom, "description": description,
                "n_echecs": len(echecs),
                "echecs": [e.split("::")[-1] for e in echecs],
                "detectee": code != 0,
            })
            print(f"{nom:22s} {len(echecs):2d} test(s) au rouge"
                  f"{'' if code else '   <-- NON DETECTEE'}")

    # Quels tests ne tombent jamais ?
    tombes = {t for r in resultats for t in r["echecs"]}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--collect-only",
         "-p", "no:cacheprovider"],
        cwd=RACINE, capture_output=True, text=True)
    tous = sorted(set(re.findall(r"^tests/test_fem\.py::(\S+)", proc.stdout, re.M)))
    jamais = [t for t in tous if t not in tombes]

    sortie = {
        "mutations": resultats,
        "n_mutations": len(resultats),
        "n_detectees": sum(r["detectee"] for r in resultats),
        "n_tests": len(tous),
        "tests_jamais_rouges": jamais,
    }
    (RACINE / "out" / "mutation.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False))
    print(f"\n{sortie['n_detectees']}/{sortie['n_mutations']} mutations detectees")
    print(f"tests jamais rouges : {jamais or 'aucun'}")


if __name__ == "__main__":
    main()
