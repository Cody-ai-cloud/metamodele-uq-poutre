"""tools/compare_sklearn.py (lot L11) : la porte du 8 decembre, sur les 12 jeux.

Lancer depuis la racine :  python tools/compare_sklearn.py [sortie.json]

Critere de la consigne : le processus gaussien est valide contre scikit-learn a 1e-6 pres. Ecarts ABSOLUS,
comme dans tools/verif_l9_donnees_reelles.py (L en nats, mu en Hz, variance en Hz^2), en deux volets :
  1. MEME FONCTION : aux hyperparametres appris par le depot, L, mu et la variance latente sur les 800 points
     de test (coquilles S0 a S3) coincident avec scikit-learn a 1e-6 pres ;
  2. MEME SOMMET : M1 (cinq departs, gp.fit_hyperparams) et GaussianProcessRegressor (cinq departs aussi)
     trouvent la meme valeur maximale L*, a 1e-6 pres. Teste avec l'optimiseur par defaut de scikit-learn,
     puis avec les tolerances de gp.OPTIONS.
Imprime aussi, SANS en faire un critere, l'ecart sur psi* et sur les predictions de deux modeles optimises
chacun de son cote : il est fixe par le plancher d'arrondi de L (page L11, section 8.3), et deux montees du
depot arrivees au meme sommet s'ecartent d'autant entre elles.
"""
import json, sys, time, warnings
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import gp as G                                                              # noqa: E402
import sk_reference as S                                                    # noqa: E402

warnings.filterwarnings("ignore")      # ConvergenceWarning de scikit-learn quand une borne est atteinte
TOL = 1e-6


def main():
    d = np.load(RACINE / "data" / "doe.npz")
    Us = np.vstack([d[f"test_S{k}_U"] for k in range(4)])          # (800, 4), comme verif_l9
    psi0 = np.sqrt(G.START_MIN * G.START_MAX)                       # point initial du noyau scikit-learn
    lignes, ok_fonction, ok_sommet = [], True, True
    print(f"{'jeu':<14} {'L*':>10} | meme fonction : dL    dmu    dvar  | meme sommet : dL* defaut  dL* serre"
          f" | info : dpsi serre  dmu serre")
    for N in (50, 100, 200, 400):
        for g in (0, 1, 2):
            nom = f"train_N{N}_g{g}"
            U, y = d[f"{nom}_U"], d[f"{nom}_y"]
            yc = (y - y.mean()) / y.std()
            moi = G.fit_hyperparams(U, yc, n_starts=5, seed=1000 * N + g)
            p = moi["psi"]
            gp_moi = G.GP(p[1:5], p[0], p[5]).fit(U, y)
            mu, var = gp_moi.predict(Us)
            # 1. meme fonction, aux psi appris par le depot
            skf = S.sk_regressor(p, optimizer=None).fit(U, y)
            mu_f, var_f = S.latent_predict(skf, Us, y.std())
            f = dict(dL=abs(skf.log_marginal_likelihood_value_ - gp_moi.log_marginal_likelihood()),
                     dmu=float(np.max(np.abs(mu - mu_f))), dvar=float(np.max(np.abs(var - var_f))))
            ok_fonction &= max(f.values()) < TOL
            ligne = dict(jeu=nom, L_moi=moi["lml"], psi_moi=p.tolist(), meme_fonction=f)
            # 2. meme sommet
            for cle, opt in (("defaut", "fmin_l_bfgs_b"), ("serre", S.tight_optimizer)):
                t0 = time.time()
                sk = S.sk_regressor(psi0, n_restarts=4, seed=g, optimizer=opt).fit(U, y)
                p_sk = np.exp(S.eta_from_theta(sk.kernel_.theta))
                mu_s, var_s = S.latent_predict(sk, Us, y.std())
                L_sk = float(sk.log_marginal_likelihood_value_)
                ligne[cle] = dict(L_sk=L_sk, dL=abs(moi["lml"] - L_sk), dL_rel=abs(moi["lml"] - L_sk) / abs(L_sk),
                                  dpsi=float(np.max(np.abs(p - p_sk) / p)), ecart_psi=(np.abs(p - p_sk) / p).tolist(),
                                  dmu=float(np.max(np.abs(mu - mu_s))), dvar=float(np.max(np.abs(var - var_s))),
                                  duree_s=time.time() - t0)
                ok_sommet &= ligne[cle]["dL"] < TOL
            lignes.append(ligne)
            print(f"{nom:<14} {moi['lml']:>10.4f} |  {f['dL']:.0e} {f['dmu']:.0e} {f['dvar']:.0e} "
                  f"|  {ligne['defaut']['dL']:.1e}     {ligne['serre']['dL']:.1e}"
                  f"   |  {ligne['serre']['dpsi']:.1e}   {ligne['serre']['dmu']:.1e} Hz")
    print(f"MEME FONCTION (L, mu, var a 1e-6 aux psi appris) : {'OUI' if ok_fonction else 'NON'}")
    print(f"MEME SOMMET (|L*_moi - L*_sk| < 1e-6, deux reglages de scikit-learn) : {'OUI' if ok_sommet else 'NON'}")
    ok = ok_fonction and ok_sommet
    print("PORTE DU 8 DECEMBRE :", "FRANCHIE" if ok else "NON FRANCHIE")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(lignes, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
