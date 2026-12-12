"""tools/mutation_l14.py (lot L14) : on casse la perte ou la boucle expres, une faute a la fois,
et on verifie que tests/test_entrainement.py rougit. Une mutation qui survit montre ce que les
tests ne gardent pas.

Lancer depuis la racine :  python tools/mutation_l14.py [sortie.json]
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
CIBLE = "src/ensemble.py"
MUTATIONS = [
    ("facteur 1/2 oublie sur log sigma^2", "return 0.5 * log_var + 0.5 *", "return log_var + 0.5 *"),
    ("exp(+s) au lieu de exp(-s)", "(y - mu) ** 2 * torch.exp(-log_var)", "(y - mu) ** 2 * torch.exp(log_var)"),
    ("residu non eleve au carre", "0.5 * (y - mu) ** 2 *", "0.5 * (y - mu) *"),
    ("assertion de forme retiree de la perte",
     "assert mu.shape == log_var.shape == y.shape and mu.ndim == 1, (mu.shape, log_var.shape, y.shape)", "pass"),
    ("zero_grad retire", "optimiseur.zero_grad()            # 1.", "pass  # 1."),
    ("pas d'optimiseur retire", "optimiseur.step()                     # 5.", "pass  # 5."),
    ("meilleur etat non restaure", "membre.load_state_dict(etat_meilleur)", "pass"),
    ("arret anticipe sur la perte d'apprentissage", "if jv < meilleure:", "if ja < meilleure:"),
    ("ecart-type oublie dans la reduction", "return (y - y_bar) / sigma_y, y_bar, sigma_y",
     "return (y - y_bar), y_bar, sigma_y"),
    ("assertion d entree sur la cible retiree", "assert t_app.ndim == 1 and t_app.shape[0] == U_app.shape[0], (t_app.shape, U_app.shape)",
     "pass"),
]


def lancer(dossier):
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        "tests/test_entrainement.py"], cwd=dossier, capture_output=True, text=True)
    return r.returncode, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]


def main():
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for sous in ("src", "tests", "data"):
            shutil.copytree(RACINE / sous, tmp / sous, ignore=shutil.ignore_patterns("__pycache__"))
        original = (tmp / CIBLE).read_text(encoding="utf-8")
        code, ligne = lancer(tmp)
        assert code == 0, "les tests doivent passer AVANT les mutations : " + ligne
        for nom, avant, apres in MUTATIONS:
            assert original.count(avant) == 1, f"motif introuvable ou ambigu : {nom}"
            (tmp / CIBLE).write_text(original.replace(avant, apres), encoding="utf-8")
            code, ligne = lancer(tmp)
            res.append(dict(mutation=nom, attrapee=code != 0, sortie=ligne))
            print(("ATTRAPEE " if code else "SURVIT   ") + nom + "  |  " + ligne)
        (tmp / CIBLE).write_text(original, encoding="utf-8")
    n = sum(r["attrapee"] for r in res)
    print(f"{n}/{len(res)} mutations attrapees")
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
