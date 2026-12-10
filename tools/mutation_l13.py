"""tools/mutation_l13.py (lot L13) -- les tests de tests/test_backprop.py attrapent-ils de vraies fautes ?

Copie src/ et tests/ dans un dossier temporaire, y introduit UNE faute a la fois, relance pytest.
Lancer depuis la racine :  python tools/mutation_l13.py sortie.json
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
FICHIER = "src/backprop_numpy.py"
FAUTES = [
    ("pente de tanh : 1 - u au lieu de 1 - u^2", "(1.0 - u_sortie ** 2)", "(1.0 - u_sortie)"),
    ("pente de tanh oubliee", "return du * (1.0 - u_sortie ** 2)", "return du"),
    ("tanh applique deux fois (Z et u confondus)", "dZ = retour_tanh(du, memo[k])", "dZ = retour_tanh(du, np.tanh(memo[k]))"),
    ("biais : moyenne au lieu de somme sur le paquet", "db = dZ.sum(axis=0)", "db = dZ.mean(axis=0)"),
    ("poids : moyenne au lieu de somme sur le paquet", "dW = dZ.T @ u_in", "dW = dZ.T @ u_in / u_in.shape[0]"),
    ("une couche sautee dans la descente", "if k > 0:", "if k > 1:"),
    ("activation aussi sur la sortie (aller)", "A = np.tanh(Z) if k < dernier else Z", "A = np.tanh(Z)"),
    ("perte : 1/N oublie dans dJ/dS", "return 0.5 * float(np.sum(E ** 2)) / N, E / N", "return 0.5 * float(np.sum(E ** 2)) / N, E"),
    ("difference finie decentree", "g[j] = (Jp - Jm) / (2.0 * h)", "g[j] = (Jp - perte_quadratique(aller(X, couches), Cible)[0]) / h"),
    ("plancher ignore dans l'erreur par composante", "np.maximum(np.maximum(np.abs(g_an), np.abs(g_df)), plancher)", "np.maximum(np.abs(g_an), np.abs(g_df))"),
]

res = []
for nom, avant, apres in FAUTES:
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(RACINE / "src", Path(d) / "src")
        shutil.copytree(RACINE / "tests", Path(d) / "tests")
        f = Path(d) / FICHIER
        s = f.read_text(encoding="utf-8")
        assert s.count(avant) == 1, nom
        f.write_text(s.replace(avant, apres), encoding="utf-8")
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_backprop.py"],
                           cwd=d, capture_output=True, text=True)
        tombes = sorted({l.split("::")[1].split(" ")[0].split("[")[0] for l in p.stdout.splitlines() if l.startswith("FAILED")})
        res.append(dict(faute=nom, attrapee=p.returncode != 0, tests=tombes))
        print(("ATTRAPEE " if p.returncode else "RATEE    ") + nom, tombes)
Path(sys.argv[1] if len(sys.argv) > 1 else "mutations_l13.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
