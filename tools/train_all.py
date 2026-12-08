"""tools/train_all.py (lot L11) : entraine M1 sur les 12 jeux d'apprentissage et SAUVE les hyperparametres.

Lancer depuis la racine du depot :  python tools/train_all.py
Sortie : data/hyperparams_m1.json, une entree par jeu (N, graine, psi, eta, L atteinte, bornes actives,
les cinq montees). Graine des departs : 1000 N + g, ecrite en clair pour qu'on puisse refaire un jeu seul.
"""
import json, sys, time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import gp as G                                                              # noqa: E402

NOMS = ("sigma_f", "ell_1", "ell_2", "ell_3", "ell_4", "sigma_n")


def main():
    d = np.load(RACINE / "data" / "doe.npz")
    sortie, t_total = {}, time.time()
    print(f"{'jeu':<14} {'L*':>11}  " + " ".join(f"{n:>9}" for n in NOMS) + "   bornes   montees   t")
    for N in (50, 100, 200, 400):
        for g in (0, 1, 2):
            nom = f"train_N{N}_g{g}"
            U, y = d[f"{nom}_U"], d[f"{nom}_y"]
            yc = (y - y.mean()) / y.std()                                    # ddof = 0, comme GP.fit
            t0 = time.time()
            r = G.fit_hyperparams(U, yc, n_starts=5, seed=1000 * N + g)
            dt = time.time() - t0
            lmls = [run["lml"] for run in r["runs"]]
            n_ok = int(np.sum(np.array(lmls) > r["lml"] - 1e-6))            # montees arrivees au meilleur
            sortie[nom] = dict(N=N, graine=g, seed_departs=1000 * N + g,
                               psi=dict(zip(NOMS, r["psi"].tolist())), eta=r["eta"].tolist(),
                               lml=r["lml"], bornes_actives=dict(zip(NOMS, r["bounds"].tolist())),
                               y_moyenne_Hz=float(y.mean()), y_ecart_type_Hz=float(y.std()),
                               montees=[dict(lml=run["lml"], nfev=run["nfev"], message=run["message"])
                                        for run in r["runs"]],
                               duree_s=dt)
            b = "".join({-1: "-", 0: ".", 1: "+"}[int(v)] for v in r["bounds"])
            print(f"{nom:<14} {r['lml']:>11.4f}  " + " ".join(f"{v:>9.4g}" for v in r["psi"])
                  + f"   {b}   {n_ok}/5   {dt:.1f}s")
    (RACINE / "data" / "hyperparams_m1.json").write_text(json.dumps(sortie, indent=1), encoding="utf-8")
    print(f"12 jeux en {time.time() - t_total:.0f} s -> data/hyperparams_m1.json")
    print("bornes : '-' collee en bas, '+' collee en haut, '.' libre (ordre sigma_f, ell_1..4, sigma_n)")


if __name__ == "__main__":
    main()
