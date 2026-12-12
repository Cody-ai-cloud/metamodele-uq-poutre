"""tools/mutation_l15_l16.py (lots L15, L16) : on casse la decomposition ou les metriques expres, une faute a la fois,
et on verifie que tests/test_entrainement.py rougit. Une mutation qui survit montre ce que les
tests ne gardent pas.

Lancer depuis la racine :  python tools/mutation_l15_l16.py [sortie.json]
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MUTATIONS = [
    ("src/ensemble.py", "division par NM - 1 (ddof = 1)", "var_epi = ((MU - mu_bar) ** 2).mean(axis=0)",
     "var_epi = ((MU - mu_bar) ** 2).sum(axis=0) / (MU.shape[0] - 1)"),
    ("src/ensemble.py", "moyenne des ecarts-types au lieu des variances", "var_alea = VAR.mean(axis=0)",
     "var_alea = np.sqrt(VAR).mean(axis=0) ** 2"),
    ("src/ensemble.py", "moyenne sur l'axe des points", "mu_bar = MU.mean(axis=0)", "mu_bar = MU.mean(axis=1, keepdims=True).mean(axis=0) * 0 + MU.mean()"),
    ("src/ensemble.py", "ecarts non eleves au carre", "((MU - mu_bar) ** 2)", "(np.abs(MU - mu_bar))"),
    ("src/ensemble.py", "exponentielle oubliee", "decomposer_variance(MU, np.exp(LOGVAR))", "decomposer_variance(MU, np.abs(LOGVAR))"),
    ("src/ensemble.py", "retour en Hz : sigma_y au lieu de sigma_y^2", "s2 = sigma_y ** 2", "s2 = sigma_y"),
    ("src/ensemble.py", "meme graine pour tous les membres", "m = creer_membre(g)", "m = creer_membre(0)"),
    ("src/calibration.py", "constante log 2 pi oubliee", "0.5 * np.log(2.0 * np.pi * sigma ** 2)", "0.5 * np.log(sigma ** 2)"),
    ("src/calibration.py", "z unilateral (1,645) au lieu de bilateral", "return norm.ppf(0.5 * (1.0 + p))", "return norm.ppf(p)"),
    ("src/calibration.py", "Z95 a 1,645", "Z95 = float(norm.ppf(0.975))", "Z95 = float(norm.ppf(0.95))"),
    ("src/calibration.py", "largeur sans le facteur 2", "np.median(2.0 * z *", "np.median(z *"),
    ("src/calibration.py", "inegalite stricte sur la borne", "np.abs(y - mu) <= z * sigma", "np.abs(y - mu) < z * sigma"),
    ("src/calibration.py", "sigma au carre oublie dans la nll", "0.5 * ((y - mu) / sigma) ** 2", "0.5 * ((y - mu) / sigma)"),
]
TESTS = ["tests/test_ensemble.py", "tests/test_calibration.py"]


def lancer(dossier):
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        *TESTS], cwd=dossier, capture_output=True, text=True)
    return r.returncode, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]


def main():
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for sous in ("src", "tests", "data"):
            shutil.copytree(RACINE / sous, tmp / sous, ignore=shutil.ignore_patterns("__pycache__"))
        code, ligne = lancer(tmp)
        assert code == 0, "les tests doivent passer AVANT les mutations : " + ligne
        for cible, nom, avant, apres in MUTATIONS:
            original = (tmp / cible).read_text(encoding="utf-8")
            assert original.count(avant) == 1, f"motif introuvable ou ambigu : {nom}"
            (tmp / cible).write_text(original.replace(avant, apres), encoding="utf-8")
            code, ligne = lancer(tmp)
            (tmp / cible).write_text(original, encoding="utf-8")
            res.append(dict(mutation=nom, attrapee=code != 0, sortie=ligne))
            print(("ATTRAPEE " if code else "SURVIT   ") + nom + "  |  " + ligne)
    n = sum(r["attrapee"] for r in res)
    print(f"{n}/{len(res)} mutations attrapees")
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
