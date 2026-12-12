"""tools/evaluer_modeles.py (lots L15, L16, L17) : entraine et evalue M0, M1 et M2 sur les 12 jeux
d'apprentissage, et SAUVE leurs predictions sur les 4 coquilles de test.

Lancer depuis la racine :  python tools/evaluer_modeles.py
Sorties :
  data/predictions.npz       -- pour chaque (modele, jeu, coquille) : mu et sigma en Hz ;
                                pour M2 en plus var_alea et var_epi en Hz^2 (lot L15).
  data/evaluation_meta.json  -- reglages, duree, epoques retenues par membre.
Les figures et les tableaux (src/figures.py) ne relisent QUE ces fichiers : aucun chiffre recopie.

Reglages :
  M0 : RidgeM0 du lot L7 (lambda par validation croisee a 5 plis) ; sigma = ecart-type hors-pli, constant.
  M1 : GP du lot L8 avec les hyperparametres SAUVES par tools/train_all.py (data/hyperparams_m1.json) ;
       sigma^2 = variance de la fonction latente (spec section 4), sans le bruit sigma_n^2.
  M2 : NM = 5 membres, reglages retenus au lot L14 (lr 1e-3, paquets de 32, 3000 epoques, patience 200),
       20 % de validation pour l'arret anticipe (graine 0), graines des membres 0..4.
Reproductible bit a bit : torch.set_num_threads(1) dans chaque processus, graines entieres litterales.
Deux processus en parallele (un jeu chacun) ; l'ordre des calculs dans un processus ne change pas.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

TAILLES, GRAINES, COQ = (50, 100, 200, 400), (0, 1, 2), ("S0", "S1", "S2", "S3")
REGLAGES_M2 = dict(lr=1e-3, taille=32, n_epoques=3000, patience=200)


def un_jeu(nom):
    import torch
    torch.set_num_threads(1)
    import ensemble as E, gp as G, ridge as R
    d = np.load(RACINE / "data" / "doe.npz")
    hyp = json.loads((RACINE / "data" / "hyperparams_m1.json").read_text(encoding="utf-8"))[nom]
    U, y = d[f"{nom}_U"], d[f"{nom}_y"]
    out, meta, t0 = {}, dict(jeu=nom), time.time()
    m0 = R.RidgeM0().fit(U, y)
    p = hyp["psi"]
    m1 = G.GP([p["ell_1"], p["ell_2"], p["ell_3"], p["ell_4"]], p["sigma_f"], p["sigma_n"]).fit(U, y)
    membres, infos, y_bar, sigma_y = E.entrainer_ensemble(U, y, **REGLAGES_M2)
    meta.update(lambda_m0=m0.lam_, sigma_m0=m0.sigma_, membres=infos, y_bar_m2=y_bar, sigma_y_m2=sigma_y)
    for c in COQ:
        Us = d[f"test_{c}_U"]
        mu, demi = m0.predict(Us)
        out[f"M0_{nom}_{c}_mu"], out[f"M0_{nom}_{c}_sigma"] = mu, demi / 1.959964
        mu, var = m1.predict(Us)
        assert np.all(var > 0), f"M1 : variance nulle sur {nom} {c}"
        out[f"M1_{nom}_{c}_mu"], out[f"M1_{nom}_{c}_sigma"] = mu, np.sqrt(var)
        p2 = E.predire_ensemble_hz(membres, Us, y_bar, sigma_y)
        out[f"M2_{nom}_{c}_mu"], out[f"M2_{nom}_{c}_sigma"] = p2["mu"], np.sqrt(p2["var_tot"])
        out[f"M2_{nom}_{c}_var_alea"], out[f"M2_{nom}_{c}_var_epi"] = p2["var_alea"], p2["var_epi"]
    meta["duree_s"] = time.time() - t0
    print(f"{nom:<14} {meta['duree_s']:6.1f} s  epoques retenues M2 : "
          + " ".join(str(i["epoque_meilleure"]) for i in infos), flush=True)
    return out, meta


def main():
    jeux = [f"train_N{N}_g{g}" for N in TAILLES for g in GRAINES][::-1]     # les plus longs d'abord
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(un_jeu, jeux, chunksize=1)
    tout = {}
    for out, _ in res:
        tout.update(out)
    np.savez_compressed(RACINE / "data" / "predictions.npz", **tout)
    meta = dict(reglages_m2=REGLAGES_M2, NM=5, part_validation_m2=0.2, jeux={m["jeu"]: m for _, m in res},
                duree_totale_s=time.time() - t0)
    (RACINE / "data" / "evaluation_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"12 jeux en {meta['duree_totale_s']:.0f} s -> data/predictions.npz, data/evaluation_meta.json")


if __name__ == "__main__":
    main()
