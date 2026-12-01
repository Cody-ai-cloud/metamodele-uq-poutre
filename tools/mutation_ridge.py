"""Test de mutation de M0 : on casse src/ridge.py expres, une faute a la fois,
et on verifie que tests/test_ridge.py rougit. Un test qui ne tombe sur aucune
de ces fautes ne protege de rien (consigne L5).

Lancer, depuis la racine du depot :  python tools/mutation_ridge.py
Le depot n'est jamais modifie : chaque mutation tourne dans une copie temporaire.
"""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

RACINE = pathlib.Path(__file__).resolve().parent.parent

MUTATIONS = [
    ("sans lambda",
     "np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)",
     "np.linalg.solve(X.T @ X + 0 * np.eye(p), X.T @ y)"),
    ("signe de lambda",
     "X.T @ X + lam * np.eye(p)",
     "X.T @ X - lam * np.eye(p)"),
    ("intercept non penalise",
     "X.T @ X + lam * np.eye(p), X.T @ y)",
     "X.T @ X + lam * np.diag([0] + [1] * (p - 1)), X.T @ y)"),
    ("second membre fausse",
     "X.T @ y)",
     "X.T @ y * 1.0001)"),
    ("pli : validation dans l'entrainement",
     "np.setdiff1d(perm, f)",
     "perm"),
    ("monomes croises omis",
     "for idx in combinations_with_replacement(range(D), deg):",
     "for idx in [c for c in combinations_with_replacement(range(D), deg) if len(set(c)) == 1]:"),
    ("sigma sur residus d'entrainement",
     "r = oof_residuals(X, y, self.lam_, folds)",
     "r = y - X @ self.theta_"),
    ("CV : erreur de normalisation",
     "mse[i] = sse / len(y)",
     "mse[i] = sse / len(y) * 1.02"),
    ("intervalle non constant",
     "return mu, np.full(len(mu), z * self.sigma_)",
     "return mu, z * self.sigma_ * (1 + np.abs(P[:, 1]))"),
    ("dof : filtre en s au lieu de s^2",
     "np.sum(s**2 / (s**2 + lam))",
     "np.sum(s / (s + lam))"),
]

base = (RACINE / "src" / "ridge.py").read_text(encoding="utf-8")
resultats = []
for nom, ancien, nouveau in MUTATIONS:
    if base.count(ancien) < 1:
        resultats.append((nom, None, "fragment introuvable : ridge.py a change, mettre la mutation a jour"))
        continue
    with tempfile.TemporaryDirectory() as d:
        w = pathlib.Path(d)
        for sous in ["src", "tests", "data"]:
            shutil.copytree(RACINE / sous, w / sous)
        shutil.copy(RACINE / "pytest.ini", w / "pytest.ini")
        (w / "src" / "ridge.py").write_text(base.replace(ancien, nouveau, 1), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no",
                            "tests/test_ridge.py"], cwd=w, capture_output=True, text=True, timeout=300)
        tombes = re.findall(r"FAILED \S+::(\w+)", r.stdout)
        resultats.append((nom, r.returncode != 0, ", ".join(tombes) or "—"))

print(f"{'mutation':<40} {'suite':<10} tests tombes")
print("-" * 100)
for nom, rouge, info in resultats:
    etat = "?" if rouge is None else ("ROUGE" if rouge else "** VERT **")
    print(f"{nom:<40} {etat:<10} {info}")
detectees = sum(1 for _, rouge, _ in resultats if rouge)
print("-" * 100)
print(f"{detectees} / {len(resultats)} mutations detectees.")
