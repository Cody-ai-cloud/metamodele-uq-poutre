"""tools/l12_chiffres.py (lot L12) : tous les nombres du cours L12, calcules sur TON depot
(data/doe.npz, src/ridge.py, src/ensemble.py, src/mlp_numpy.py).

Lancer depuis la racine :  python tools/l12_chiffres.py sortie.json
Les mesures de temps dependent de la machine ; tout le reste est reproductible a l'identique
(graines entieres litterales, aucun hash()).
"""
import json, math, sys, time
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import ensemble as E
import mlp_numpy as M
from ridge import RidgeM0, poly_features

R = {}
d = np.load(RACINE / "data" / "doe.npz")
U, f = d["train_N400_g0_U"], d["train_N400_g0_y"]          # f1 en Hz (le jeu stocke f1 brut)
U0, f0 = d["test_S0_U"], d["test_S0_y"]
U3 = d["test_S3_U"]
N = len(f)
R["donnees"] = dict(N=N, f_min=f.min(), f_max=f.max(), f_moy=f.mean(), f_ec=f.std())

# ---------- 0.1 (a) : sans activation, le meilleur reseau = le meilleur modele affine
A = np.column_stack([np.ones(N), U])                         # (400, 5)
coef, *_ = np.linalg.lstsq(A, f, rcond=None)
pred_tr = A @ coef
pred_s0 = np.column_stack([np.ones(len(f0)), U0]) @ coef
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
m0 = RidgeM0().fit(U, f)
mu0, _ = m0.predict(U0)
R["affine"] = dict(coef=coef.tolist(), rmse_tr=rmse(f - pred_tr), rmse_s0=rmse(f0 - pred_s0),
                   r2_tr=1 - np.sum((f - pred_tr) ** 2) / np.sum((f - f.mean()) ** 2),
                   rmse_m0_s0=rmse(f0 - mu0), p_m0=poly_features(U[:1]).shape[1],
                   ec_s0=float(f0.std()))
R["affine"]["n_neg_tr"] = int(np.sum(pred_tr < 0))
# figure : la coupe u2 = u3 = u4 = 0, u1 de -1 a 1 -- simulateur, meilleur affine, M0
from beam_fem import f1_batch
from doe import vers_simulateur
c = np.linspace(-1.0, 1.0, 201)
Uc = np.column_stack([c, np.zeros((len(c), 3))])
f_c = f1_batch(vers_simulateur(Uc))
R["fig_affine"] = dict(u1=c.tolist(), f=f_c.tolist(),
                       aff=(np.column_stack([np.ones(len(c)), Uc]) @ coef).tolist(),
                       m0=m0.predict(Uc)[0].tolist())
R["coupe"] = dict(f_bas=float(f_c[0]), f_haut=float(f_c[-1]), f_mil=float(f_c[100]))

# un reseau a activations identite EST affine : verification sur un membre tire au hasard
couches = E.poids_numpy(E.creer_membre(1))
W_eq, b_eq = M.affine_equivalente(couches)
S_id = M.aller(U, couches, activation=M.identite)
R["identite"] = dict(ecart=float(np.max(np.abs(U @ W_eq.T + b_eq - S_id))), forme_Weq=list(W_eq.shape))

# ---------- 0.1 (b) : une sortie "variance" brute serait negative pour une part des points
neg = []
for g in range(5):
    S = M.aller(U, E.poids_numpy(E.creer_membre(g)))
    neg.append(float(np.mean(S[:, 1] < 0)))
R["brut"] = dict(frac_neg=neg, min=min(neg), max=max(neg))

# ---------- 0.1 (c) : boucles contre calcul matriciel, 800 points de test, un membre
Ut = np.vstack([d[f"test_S{k}_U"] for k in range(4)])          # (800, 4)
membre = E.creer_membre(0)
couches0 = E.poids_numpy(membre)

def chrono(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t))

t_bou = chrono(lambda: M.aller_boucles(Ut, couches0), 3)
t_np = chrono(lambda: M.aller(Ut, couches0), 50)
t_to = chrono(lambda: E.predire(membre, Ut), 50)
R["temps"] = dict(boucles=t_bou, numpy=t_np, torch=t_to, rapport=t_bou / t_np,
                  produits=800 * (4 * 64 + 64 * 64 + 64 * 2))

# ---------- notion C : tanh contre ReLU le long de la droite u = (u1, 0, 0, 0), u1 dans [-2, 2]
t = np.linspace(-2.0, 2.0, 40001)
L = np.column_stack([t, np.zeros((len(t), 3))])
cs = E.poids_numpy(E.creer_membre(4))
mu_tanh = M.aller(L, cs)[:, 0]
mu_relu = M.aller(L, cs, activation=M.relu)[:, 0]
Z1 = L @ cs[0][0].T + cs[0][1]
Z2r = M.relu(Z1) @ cs[1][0].T + cs[1][1]
casses = int(np.sum(np.diff(np.sign(Z1), axis=0) != 0) + np.sum(np.diff(np.sign(Z2r), axis=0) != 0))
d2 = lambda m: np.abs(np.diff(m, 2)) / (t[1] - t[0]) ** 2
R["relu"] = dict(casses=casses, d2_max_tanh=float(d2(mu_tanh).max()), d2_max_relu=float(d2(mu_relu).max()),
                 d2_med_relu=float(np.median(d2(mu_relu))))
pas = 50
R["fig_relu"] = dict(t=t[::pas].tolist(), pente_tanh=np.gradient(mu_tanh, t)[::pas].tolist(),
                     pente_relu=np.gradient(mu_relu, t)[::pas].tolist())

# saturation de tanh a l'initialisation : pente moyenne 1 - tanh^2 par couche, sur S0 et sur S3
sat = {}
for nom, P in (("S0", U0), ("S3", U3)):
    Z1 = P @ couches0[0][0].T + couches0[0][1]
    Z2 = np.tanh(Z1) @ couches0[1][0].T + couches0[1][1]
    sat[nom] = dict(pente1=float(np.mean(1 - np.tanh(Z1) ** 2)), pente2=float(np.mean(1 - np.tanh(Z2) ** 2)),
                    frac1=float(np.mean(np.abs(Z1) > 2)), frac2=float(np.mean(np.abs(Z2) > 2)),
                    zmax1=float(np.abs(Z1).max()))
R["saturation"] = sat

# ---------- livrable : NumPy contre PyTorch sur 3 exemples
X3 = np.array([[-0.6, 0.4, 0.0, 0.0], [0.2, -0.8, 0.0, 0.0], [0.8, 0.6, 0.0, 0.0]])
liv = {}
for nom, dt in (("f64", torch.float64), ("f32", torch.float32)):
    m = E.creer_membre(0, dtype=dt)
    S_np = M.aller(X3, E.poids_numpy(m))
    with torch.no_grad():
        S_t = m(torch.as_tensor(X3, dtype=dt)).numpy().astype(np.float64)
    liv[nom] = dict(abs=float(np.max(np.abs(S_np - S_t))), rel=float(np.max(np.abs(S_np - S_t)) / np.max(np.abs(S_t))),
                    S=S_t.tolist())
liv["borne64"] = 3 * 65 * 2.0 ** -53
liv["borne32"] = 3 * 65 * 2.0 ** -24
R["livrable"] = liv

# ---------- paquets : nombre de pas par epoque
R["paquets"] = {f"N{n}_b{b}": dict(pas=math.ceil(n / b), dernier=n - (math.ceil(n / b) - 1) * b)
                for n in (50, 100, 200, 400) for b in (32, 64)}
R["parametres"] = dict(c1=4 * 64 + 64, c2=64 * 64 + 64, c3=64 * 2 + 2, total=M.nombre_parametres(),
                       mini=M.nombre_parametres((4, 3, 2)))

# ---------- exemple chiffre : mini-reseau 4 -> 3 -> 2 sur les 3 points
W1 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]])
b1 = np.array([0.0, 0.5, 0.0])
W2 = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
b2 = np.array([0.0, -1.0])
Z1 = X3 @ W1.T + b1
T1 = np.tanh(Z1)
S = T1 @ W2.T + b2
We, be = M.affine_equivalente([(W1, b1), (W2, b2)])
R["ex"] = dict(X=X3.tolist(), W1=W1.tolist(), b1=b1.tolist(), W2=W2.tolist(), b2=b2.tolist(),
               Z1=Z1.tolist(), T1=T1.tolist(), S=S.tolist(), var=np.exp(S[:, 1]).tolist(),
               sd=np.exp(0.5 * S[:, 1]).tolist(),
               Sid=(X3 @ We.T + be).tolist(), Weq=We.tolist(), beq=be.tolist(),
               R1=M.relu(Z1).tolist(), Srelu=(M.relu(Z1) @ W2.T + b2).tolist())

R["versions"] = dict(numpy=np.__version__, torch=torch.__version__)
json.dump(R, open(sys.argv[1], "w", encoding="utf-8"), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if not k.startswith("fig")}, indent=1, default=float)[:6000])
