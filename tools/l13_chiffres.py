"""tools/l13_chiffres.py (lot L13) : tous les nombres du cours L13.

Lancer depuis la racine du depot :   python tools/l13_chiffres.py sortie.json
Tout est reproductible a l'identique (graines entieres litterales), sauf les temps de calcul.
Les points d'entree sont tires dans [-1, 1]^4 (graine 0) : le contrat de correction porte sur le
code, pas sur les donnees. Si data/doe.npz existe, le controle est refait sur train_N400_g0 en fin.
"""
import json, sys, time, types
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import ensemble as E
import mlp_numpy as M
import backprop_numpy as B

R = {}

# ------------------------------------------------------------------ 1. le mini-reseau 2 -> 3 -> 1
x = np.array([[0.5, -1.0]])                                     # un point, shape (1, 2)
W1 = np.array([[0.2, -0.4], [0.7, 0.1], [-0.3, 0.5]])           # (3, 2)
b1 = np.array([0.1, 0.0, -0.2])                                 # (3,)
W2 = np.array([[0.6, -0.5, 0.3]])                               # (1, 3)
b2 = np.array([0.05])                                           # (1,)
y = np.array([[1.0]])                                           # cible, shape (1, 1)
mini = [(W1, b1), (W2, b2)]
Z1 = M.couche(x, W1, b1); X1 = np.tanh(Z1); S = M.couche(X1, W2, b2)
J, dS = B.perte_quadratique(S, y)
S2, memo = B.aller_memo(x, mini)
grads = B.retour(dS, mini, memo)
dX1 = dS @ W2
dZ1 = dX1 * (1 - X1 ** 2)
g_mini = B.aplatir(grads)
g_mini_df = B.gradient_df(x, y, mini, h=1e-5)
R["mini"] = dict(x=x.tolist(), Z1=Z1.tolist(), X1=X1.tolist(), S=S.tolist(), J=J, dS=dS.tolist(),
                 pente=(1 - X1 ** 2).tolist(), dX1=dX1.tolist(), dZ1=dZ1.tolist(),
                 dW2=grads[1][0].tolist(), db2=grads[1][1].tolist(),
                 dW1=grads[0][0].tolist(), db1=grads[0][1].tolist(),
                 p=int(g_mini.size), err=B.erreur_relative_globale(g_mini, g_mini_df),
                 g_df=g_mini_df.tolist())
assert np.array_equal(S, S2)
# "A toi de finir" : le meme reseau, cible y = 0
J0m, dS0 = B.perte_quadratique(S, np.zeros((1, 1)))
gr0 = B.retour(dS0, mini, memo)
R["mini_y0"] = dict(J=J0m, dS=dS0.tolist(), dX1=(dS0 @ W2).tolist(), dZ1=((dS0 @ W2) * (1 - X1 ** 2)).tolist(),
                    dW2=gr0[1][0].tolist(), dW1=gr0[0][0].tolist(), db1=gr0[0][1].tolist())

# ------------------------------------------------------------------ 2. un membre de M2, 4 -> 64 -> 64 -> 2
rng = np.random.default_rng(0)
N = 400
X = rng.uniform(-1.0, 1.0, size=(N, 4))
Cible = rng.normal(size=(N, 2))
membre = E.creer_membre(0)
couches = E.poids_numpy(membre)
p = int(B.aplatir(couches).size)
J0, gr = B.perte_et_gradient(X, Cible, couches)
g_an = B.aplatir(gr)
g_df = B.gradient_df(X, Cible, couches, h=1e-5)
err_glob = B.erreur_relative_globale(g_an, g_df)
gmax = float(np.max(np.abs(g_an)))
comp_sans = B.erreur_relative_composantes(g_an, g_df, plancher=0.0)
# borne du bruit d'arrondi d'une difference centree (lot L10, D3) : delta_mach * |J| / h
borne_bruit = float(np.finfo(float).eps * abs(J0) / 1e-5)
plancher = borne_bruit / 1e-6                     # sous ce plancher, 1e-6 est plus fin que le bruit
comp_avec = B.erreur_relative_composantes(g_an, g_df, plancher=plancher)

# torch.autograd sur le MEME reseau
Xt = torch.as_tensor(X); Cible_t = torch.as_tensor(Cible)
membre.zero_grad()
St = membre(Xt)
Jt = 0.5 * ((St - Cible_t) ** 2).sum() / N
Jt.backward()
g_torch = np.concatenate([np.concatenate([m.weight.grad.numpy().ravel(), m.bias.grad.numpy().ravel()])
                          for m in membre if isinstance(m, torch.nn.Linear)])
R["m2"] = dict(N=N, p=p, J=J0, err_glob=err_glob, err_torch=B.erreur_relative_globale(g_an, g_torch),
               ecart_J_torch=abs(float(Jt.detach()) - J0), gmax=gmax,
               comp_max_sans_plancher=float(comp_sans.max()), comp_max_avec_plancher=float(comp_avec.max()),
               borne_bruit=borne_bruit, plancher=plancher, ecart_abs_max=float(np.max(np.abs(g_an - g_df))),
               n_sous_plancher=int(np.sum(np.abs(g_an) < plancher)),
               pire=dict(g_an=float(g_an[np.argmax(comp_sans)]), g_df=float(g_df[np.argmax(comp_sans)])),
               g_min_abs=float(np.min(np.abs(g_an))),
               n_comp_sup_1e6_sans=int(np.sum(comp_sans > 1e-6)),
               n_comp_sup_1e6_avec=int(np.sum(comp_avec > 1e-6)))
# par couche : norme de chaque bloc du gradient
R["m2"]["normes"] = [[float(np.linalg.norm(dW)), float(np.linalg.norm(db))] for dW, db in gr]

# ------------------------------------------------------------------ 3. erreur en fonction du pas h
hs = [10.0 ** (-k) for k in range(1, 12)]
R["balayage"] = dict(h=hs, err=[B.erreur_relative_globale(g_an, B.gradient_df(X, Cible, couches, h=hh)) for hh in hs])


# ------------------------------------------------------------------ 4. les couts : temps et memoire
def chrono(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


t_aller = chrono(lambda: M.aller(X, couches), 200)
t_aller_retour = chrono(lambda: B.perte_et_gradient(X, Cible, couches), 200)
t_df = chrono(lambda: B.gradient_df(X, Cible, couches), 2)

# mode direct (forward mode) : une passe par direction, donc p passes pour le gradient complet
from torch.func import functional_call, jvp
noms = [n for n, _ in membre.named_parameters()]
params = {n: q.detach().clone() for n, q in membre.named_parameters()}


def J_de(par):
    S_ = functional_call(membre, par, (Xt,))
    return 0.5 * ((S_ - Cible_t) ** 2).sum() / N


def gradient_mode_direct():
    out = []
    for n in noms:
        q = params[n]
        for j in range(q.numel()):
            tang = {m: torch.zeros_like(params[m]) for m in noms}
            tang[n].view(-1)[j] = 1.0
            out.append(float(jvp(J_de, (params,), (tang,))[1]))
    return np.array(out)


t0 = time.perf_counter(); g_fwd = gradient_mode_direct(); t_direct = time.perf_counter() - t0


def torch_retour():
    membre.zero_grad()
    J_ = 0.5 * ((membre(Xt) - Cible_t) ** 2).sum() / N
    J_.backward()


t_torch_av = chrono(lambda: membre(Xt), 200)
t_torch_ar = chrono(torch_retour, 200)
R["temps"] = dict(aller=t_aller, aller_retour=t_aller_retour, retour_sur_aller=t_aller_retour / t_aller,
                  df=t_df, df_sur_aller=t_df / t_aller, direct=t_direct, direct_sur_aller=t_direct / t_aller,
                  torch_aller=t_torch_av, torch_aller_retour=t_torch_ar,
                  torch_rapport=t_torch_ar / t_torch_av, err_direct=B.erreur_relative_globale(g_an, g_fwd),
                  n_aller_df=2 * p)

# memoire : ce que garde notre aller_memo, et ce que garde torch (crochets sur les tenseurs gardes)
stock_np = sum(a.size for a in B.aller_memo(X, couches)[1])
gardes = []


def pack(t):
    gardes.append((tuple(t.shape), t.numel(), t.data_ptr()))
    return t


with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    Jh = 0.5 * ((membre(Xt) - Cible_t) ** 2).sum() / N
ptr_poids = {q.data_ptr() for q in membre.parameters()}
uniques = {}
for sh, n, ptr in gardes:
    uniques[ptr] = (sh, n)
garde_act = sum(n for ptr, (sh, n) in uniques.items() if ptr not in ptr_poids)
R["memoire"] = dict(nb_par_point_numpy=stock_np / N, octets_par_point=8 * stock_np / N,
                    torch_formes=sorted({str(sh) for ptr, (sh, n) in uniques.items() if ptr not in ptr_poids}),
                    torch_nb_par_point=garde_act / N,
                    Mo_N400=8 * stock_np / 1e6, Mo_N1e6=8 * stock_np / N * 1e6 / 1e6)

# ------------------------------------------------------------------ 5. fautes introduites une a une
SRC = (RACINE / "src" / "backprop_numpy.py").read_text(encoding="utf-8")
FAUTES = [   # (nom, fragment juste, fragment fautif) : une erreur realiste a la fois
    ("pente de tanh : 1 - u au lieu de 1 - u^2", "(1.0 - u_sortie ** 2)", "(1.0 - u_sortie)"),
    ("pente de tanh oubliee", "return du * (1.0 - u_sortie ** 2)", "return du"),
    ("tanh applique deux fois (Z et u confondus)", "dZ = retour_tanh(du, memo[k])", "dZ = retour_tanh(du, np.tanh(memo[k]))"),
    ("biais : moyenne au lieu de somme sur le paquet", "db = dZ.sum(axis=0)", "db = dZ.mean(axis=0)"),
    ("poids : moyenne au lieu de somme sur le paquet", "dW = dZ.T @ u_in", "dW = dZ.T @ u_in / u_in.shape[0]"),
    ("une couche sautee dans la descente", "if k > 0:", "if k > 1:"),
    ("activation aussi sur la sortie (aller)", "A = np.tanh(Z) if k < dernier else Z", "A = np.tanh(Z)"),
    ("perte : 1/N oublie dans dJ/dS", "return 0.5 * float(np.sum(E ** 2)) / N, E / N", "return 0.5 * float(np.sum(E ** 2)) / N, E"),
]


def module_fautif(src):
    mod = types.ModuleType("bp_faute")
    mod.__dict__["__name__"] = "bp_faute"
    exec(compile(src, "bp_faute", "exec"), mod.__dict__)
    return mod


res = []
for nom, avant, apres in FAUTES:
    assert SRC.count(avant) == 1, nom
    mod = module_fautif(SRC.replace(avant, apres))
    try:
        Jf, grf = mod.perte_et_gradient(X, Cible, couches)
        e = B.erreur_relative_globale(B.aplatir(grf), g_df)
    except Exception as ex:                                   # une faute de forme fait planter : attrape aussi
        e = float("inf")
    res.append(dict(faute=nom, err=e, attrapee=bool(e > 1e-6)))
R["fautes"] = res

# ------------------------------------------------------------------ 6. sur le vrai jeu, s'il est la
doe = RACINE / "data" / "doe.npz"
if doe.exists():
    d = np.load(doe)
    U, f = d["train_N400_g0_U"], d["train_N400_g0_y"]
    Cible_r = np.column_stack([(f - f.mean()) / f.std(), np.zeros(len(f))])
    Jd, grd = B.perte_et_gradient(U, Cible_r, couches)
    R["doe"] = dict(err=B.erreur_relative_globale(B.aplatir(grd), B.gradient_df(U, Cible_r, couches)))

out = sys.argv[1] if len(sys.argv) > 1 else "l13_chiffres.json"
Path(out).write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in R.items() if k not in ("balayage",)}, indent=1, ensure_ascii=False)[:6000])
