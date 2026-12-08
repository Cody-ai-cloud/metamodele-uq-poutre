"""tools/mutation_l10.py (lot L10) : on casse le gradient expres, une erreur a la fois, et on verifie que
tests/test_gradients.py rougit. Un test qui ne tombe sur aucune de ces erreurs ne protege de rien.

Lancer depuis la racine :  python tools/mutation_l10.py [sortie.json]
"""
import json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MUTATIONS = [
 ("facteur 1/2 oublie",          "0.5 * np.sum(Xi * dK)", "1.0 * np.sum(Xi * dK)"),
 ("K^-1 oublie dans Xi",         "Xi = np.outer(alpha, alpha) - Kinv", "Xi = np.outer(alpha, alpha)"),
 ("signe de K^-1 dans Xi",       "Xi = np.outer(alpha, alpha) - Kinv", "Xi = np.outer(alpha, alpha) + Kinv"),
 ("2 sigma_n I au lieu de 2 sigma_n^2 I", "grads.append(2.0 * sn ** 2 * I)", "grads.append(2.0 * sn * I)"),
 ("jitter independant de sigma_f", "grads = [2.0 * K + 2.0 * eps * I]", "grads = [2.0 * K]"),
 ("K au lieu de 2K (sigma_f)",   "grads = [2.0 * K + 2.0 * eps * I]", "grads = [K + eps * I]"),
 ("coefficient 5/3 -> 1",        "return (5.0 / 3.0) * sigma_f ** 2", "return 1.0 * sigma_f ** 2"),
 ("Delta^2/ell au lieu de Delta^2/ell^2", "np.exp(-a) * d[:, :, j] ** 2", "np.exp(-a) * d[:, :, j] ** 2 * ell[j]"),
 ("derivee en ell_j (facteur ell_j oublie)", "np.exp(-a) * d[:, :, j] ** 2", "np.exp(-a) * d[:, :, j] ** 2 / ell[j]"),
 ("signe de dK/d log ell_2",     "grads.append(dmatern52_dlogell(X, X, ell, sf, j))",
                                 "grads.append((-1.0 if j == 1 else 1.0) * dmatern52_dlogell(X, X, ell, sf, j))"),
]
base = (RACINE / "src" / "gp.py").read_text(encoding="utf-8")
lignes = []
for nom, old, new in MUTATIONS:
    assert base.count(old) == 1, (nom, base.count(old))
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "repo"
        shutil.copytree(RACINE / "src", w / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(RACINE / "tests", w / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(RACINE / "data", w / "data")
        shutil.copy(RACINE / "pytest.ini", w / "pytest.ini")
        (w / "src" / "gp.py").write_text(base.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", "-p", "no:cacheprovider",
                            "tests/test_gradients.py"], cwd=w, capture_output=True, text=True, timeout=300)
        m = re.search(r"(\d+) failed", r.stdout)
        lignes.append(dict(mutation=nom, rouge=r.returncode != 0, tombes=int(m.group(1)) if m else 0))
n = len(lignes)
print(f"{'mutation':<42} {'suite':<10} tests tombes / 19")
for l in lignes:
    print(f"{l['mutation']:<42} {'ROUGE' if l['rouge'] else '** VERT **':<10} {l['tombes']}")
surv = [l["mutation"] for l in lignes if not l["rouge"]]
print(f"{n - len(surv)} / {n} mutations detectees." + (f"  SURVIVANTES : {surv}" if surv else "  Aucune ne survit."))
if len(sys.argv) > 1:
    json.dump(lignes, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
