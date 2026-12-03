"""tools/verif_l9_donnees_reelles.py (lot L9) : Cholesky + log-vraisemblance sur les 12 jeux reels, contre scikit-learn.

Lancer depuis la racine :  python tools/verif_l9_donnees_reelles.py [sortie.json]
Hyperparametres fixes ('arb', ceux de L8) : l'optimisation est le lot L11.
Pour chaque jeu : ecart de L, de mu et de var a scikit-learn ; conditionnement ; les trois termes ; temps de fit.
"""
import json, sys, time, warnings
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import numpy as np
import gp as G
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern
warnings.filterwarnings("ignore")

ELL, SF, SN = np.array([1.5, 1.0, 3.0, 0.8]), 1.2, 0.05
d = np.load(RACINE / "data" / "doe.npz")
Us = np.vstack([d[f"test_S{k}_U"] for k in range(4)])
out = []
for N in (50, 100, 200, 400):
    for s in range(3):
        U, y = d[f"train_N{N}_g{s}_U"], d[f"train_N{N}_g{s}_y"]
        t = time.perf_counter(); g = G.GP(ELL, SF, SN).fit(U, y); t_fit = time.perf_counter() - t
        mu, var = g.predict(Us)
        kern = Ck(SF ** 2, "fixed") * Matern(length_scale=ELL, length_scale_bounds="fixed", nu=2.5)
        sk = GPR(kern, alpha=SN ** 2 + g.eps, optimizer=None, normalize_y=True).fit(U, y)
        m2, s2 = sk.predict(Us, return_std=True)
        T1, T2, T3 = g.lml_terms()
        w = np.linalg.eigvalsh(g.Ksig)
        row = dict(jeu=f"N{N}_g{s}", N=N, lml=float(-(T1 + T2 + T3)), T1=float(T1), T2=float(T2), T3=float(T3),
                   d_lml=float(abs(g.log_marginal_likelihood() - sk.log_marginal_likelihood_value_)),
                   d_L=float(np.max(np.abs(g.L - sk.L_))), d_mu=float(np.max(np.abs(mu - m2))),
                   d_var=float(np.max(np.abs(var - s2 ** 2))), cond=float(w[-1] / w[0]),
                   cap=float(1 + N * SF ** 2 / (SN ** 2 + g.eps)), t_fit_s=t_fit)
        out.append(row)
        print("%-8s L=%9.3f (T1 %7.3f T2 %8.3f T3 %7.3f) | ecarts sklearn L %.0e mu %.0e var %.0e | cond %.1e <= %.1e | fit %.3f s"
              % (row["jeu"], row["lml"], T1, T2, T3, row["d_lml"], row["d_mu"], row["d_var"], row["cond"], row["cap"], t_fit))
print("ecart max a scikit-learn : L %.1e, mu %.1e, var %.1e (porte du 8 dec. : 1e-6)"
      % tuple(max(r[k] for r in out) for k in ("d_lml", "d_mu", "d_var")))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
