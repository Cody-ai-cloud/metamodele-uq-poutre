"""tools/mutation_l11.py (lot L11) : on casse l'optimisation expres, une erreur a la fois, et on verifie que
tests/test_optim.py rougit. Une mutation qui survit montre ce que les tests ne gardent pas.

Lancer depuis la racine :  python tools/mutation_l11.py [sortie.json]
"""
import json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MUTATIONS = [   # (nom, fichier, texte exact, remplacement)
 ("GARDER la plus petite L",        "gp.py", 'best = max(runs, key=lambda d: d["lml"])',
                                             'best = min(runs, key=lambda d: d["lml"])'),
 ("MONTER sur +L (descendre L)",    "gp.py", "return minimize(neg_lml_and_grad, eta0",
                                             "return minimize(lml_and_grad, eta0"),
 ("un seul depart",                 "gp.py", "for eta0 in draw_starts(n_starts, seed):",
                                             "for eta0 in draw_starts(1, seed):"),
 ("tolerances par defaut",          "gp.py", "OPTIONS = dict(ftol=1e-15, gtol=1e-8, maxiter=3000)",
                                             "OPTIONS = dict()"),
 ("sigma_n ajoute sans carre",      "gp.py", "return K + (sigma_n ** 2 + eps) * np.eye(N), eps",
                                             "return K + (sigma_n + eps) * np.eye(N), eps"),
 ("conversion theta oubliee (sigma_f)", "sk_reference.py", "return np.r_[theta[0] / 2, theta[1:5], theta[5] / 2]",
                                             "return np.r_[theta[0], theta[1:5], theta[5] / 2]"),
 ("variance sklearn sans retirer le bruit", "sk_reference.py",
  "return mu, sd ** 2 - y_std ** 2 * (G.JITTER_REL * th[0] + th[5])", "return mu, sd ** 2"),
 ("jitter sklearn hors du produit", "sk_reference.py",
  "* (Matern(length_scale=psi[1:5], length_scale_bounds=(lo[1], hi[1]), nu=2.5)\n               + WhiteKernel(G.JITTER_REL, noise_level_bounds=\"fixed\"))",
  "* Matern(length_scale=psi[1:5], length_scale_bounds=(lo[1], hi[1]), nu=2.5)\n            + WhiteKernel(G.JITTER_REL, noise_level_bounds=\"fixed\")"),
]
lignes = []
for nom, fichier, old, new in MUTATIONS:
    base = (RACINE / "src" / fichier).read_text(encoding="utf-8")
    assert base.count(old) == 1, (nom, base.count(old))
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "repo"
        for sous in ("src", "tests", "data"):
            shutil.copytree(RACINE / sous, w / sous, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(RACINE / "pytest.ini", w / "pytest.ini")
        (w / "src" / fichier).write_text(base.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", "-p", "no:cacheprovider", "-rfE",
                            "tests/test_optim.py"], cwd=w, capture_output=True, text=True, timeout=600)
        m = re.search(r"(\d+) failed", r.stdout)
        e = re.search(r"(\d+) error", r.stdout)
        noms = sorted(set(re.findall(r"(?:FAILED|ERROR) tests/test_optim.py::(\w+)", r.stdout)))
        lignes.append(dict(mutation=nom, rouge=r.returncode != 0, tests=noms,
                           tombes=(int(m.group(1)) if m else 0) + (int(e.group(1)) if e else 0)))
print(f"{'mutation':<38} {'suite':<10} tests tombes / 8, lesquels")
for l in lignes:
    print(f"{l['mutation']:<38} {'ROUGE' if l['rouge'] else '** VERT **':<10} {l['tombes']}  {', '.join(l['tests'])}")
surv = [l["mutation"] for l in lignes if not l["rouge"]]
print(f"{len(lignes) - len(surv)} / {len(lignes)} mutations detectees." + (f"  SURVIVANTES : {surv}" if surv else "  Aucune ne survit."))
if len(sys.argv) > 1:
    json.dump(lignes, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
