"""tools/mutation_l12.py (lot L12) : on casse le reseau expres, une erreur a la fois, et on verifie
que tests/test_reseau.py rougit. Une mutation qui survit montre ce que les tests ne gardent pas.

Lancer depuis la racine :  python tools/mutation_l12.py [sortie.json]
"""
import json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MUTATIONS = [   # (nom, fichier, texte exact, remplacement)
 ("tanh aussi sur la sortie",      "ensemble.py",  "        if k < n_couches - 1:\n",
                                                   "        if True:\n"),
 ("ReLU au lieu de tanh",          "ensemble.py",  "activation=nn.Tanh, dtype=DTYPE",
                                                   "activation=nn.ReLU, dtype=DTYPE"),
 ("graine ignoree",                "ensemble.py",  "torch.manual_seed(graine)", "torch.manual_seed(0)"),
 ("float32 par defaut",            "ensemble.py",  "DTYPE = torch.float64", "DTYPE = torch.float32"),
 ("dernier paquet jete",           "ensemble.py",  "drop_last=False)", "drop_last=True)"),
 ("paquets non melanges",          "ensemble.py",  "shuffle=melanger,", "shuffle=False,"),
 ("W non transpose",               "mlp_numpy.py", "return X @ W.T + b ", "return X @ W + b "),
 ("biais oublie",                  "mlp_numpy.py", "return X @ W.T + b ", "return X @ W.T "),
 ("activation sur la derniere couche", "mlp_numpy.py", "A = activation(Z) if k < dernier else Z",
                                                   "A = activation(Z) if k <= dernier else Z"),
 ("tetes inversees",               "mlp_numpy.py", "mu, log_var = S[:, 0], S[:, 1]",
                                                   "mu, log_var = S[:, 1], S[:, 0]"),
 ("variance = carre au lieu d'exp", "mlp_numpy.py", "return mu, log_var, np.exp(log_var)",
                                                   "return mu, log_var, log_var ** 2"),
 ("comptage sans les biais",       "mlp_numpy.py", "sum((n_in + 1) * n_out", "sum(n_in * n_out"),
 ("affine equivalente sans biais", "mlp_numpy.py", "b_eq = W @ b_eq + b", "b_eq = W @ b_eq"),
]
lignes = []
for nom, fichier, old, new in MUTATIONS:
    base = (RACINE / "src" / fichier).read_text(encoding="utf-8")
    assert base.count(old) == 1, (nom, base.count(old))
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "repo"
        for sous in ("src", "tests"):
            shutil.copytree(RACINE / sous, w / sous, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(RACINE / "pytest.ini", w / "pytest.ini")
        (w / "src" / fichier).write_text(base.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", "-p", "no:cacheprovider", "-rfE",
                            "tests/test_reseau.py"], cwd=w, capture_output=True, text=True, timeout=600)
        m = re.search(r"(\d+) failed", r.stdout)
        e = re.search(r"(\d+) error", r.stdout)
        noms = sorted(set(re.findall(r"(?:FAILED|ERROR) tests/test_reseau.py::(\w+)", r.stdout)))
        lignes.append(dict(mutation=nom, fichier=fichier, rouge=r.returncode != 0, tests=noms,
                           tombes=(int(m.group(1)) if m else 0) + (int(e.group(1)) if e else 0)))
print(f"{'mutation':<36} {'suite':<10} tests tombes / 12, lesquels")
for l in lignes:
    print(f"{l['mutation']:<36} {'ROUGE' if l['rouge'] else '** VERT **':<10} {l['tombes']}  {', '.join(l['tests'])}")
surv = [l["mutation"] for l in lignes if not l["rouge"]]
print(f"{len(lignes) - len(surv)} / {len(lignes)} mutations detectees." + (f"  SURVIVANTES : {surv}" if surv else "  Aucune ne survit."))
if len(sys.argv) > 1:
    json.dump(lignes, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
