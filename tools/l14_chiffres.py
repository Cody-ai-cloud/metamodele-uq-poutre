"""tools/l14_chiffres.py (lot L14) : tous les nombres du cours L14, calcules sur TON depot
(data/doe.npz, src/ensemble.py, src/beam_fem.py, src/doe.py).
La coupe passe par doe.vers_simulateur puis beam_fem.f1_batch, comme doe.evaluer.

Lancer depuis la racine :  python tools/l14_chiffres.py sortie.json
Duree : environ 4 minutes sur un processeur de portable (5 entrainements complets).
Tout est reproductible a l'identique (graines entieres litterales, aucun hash()), sauf les temps.
"""
import json, math, sys, time
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import ensemble as E
import beam_fem as B
import doe as P

torch.set_num_threads(1)          # un seul fil : les sommes se font dans le meme ordre a chaque lancement
R = {}
d = np.load(RACINE / "data" / "doe.npz")
U, y = d["train_N400_g0_U"], d["train_N400_g0_y"]
Ua, ya, Uv, yv = E.separer_validation(U, y, part=0.2, graine=0)
ta, y_bar, sigma_y = E.centrer_reduire(ya)
tv = (yv - y_bar) / sigma_y
R["donnees"] = dict(N=len(y), N_app=len(ya), N_val=len(yv), y_bar=y_bar, sigma_y=sigma_y,
                    y_min=float(y.min()), y_max=float(y.max()),
                    pas_par_epoque=math.ceil(len(ya) / 32))

# ---------- exemple chiffre en dimension 3 (paquet de N_b = 3 points)
def exemple(yt, mu, s):
    yt, mu, s = (torch.tensor(v, dtype=torch.float64) for v in (yt, mu, s))
    mu.requires_grad_(True); s.requires_grad_(True)
    Ji = E.nll_gaussienne(mu, s, yt); J = Ji.mean(); J.backward()
    r = (yt - mu).detach()
    return dict(r=r.tolist(), r2=(r ** 2).tolist(), e_ms=torch.exp(-s).detach().tolist(),
                terme1=(0.5 * s).detach().tolist(), terme2=(0.5 * r ** 2 * torch.exp(-s)).detach().tolist(),
                Ji=Ji.detach().tolist(), J=float(J.detach()),
                dmu=mu.grad.tolist(), ds=s.grad.tolist(),
                dmu_main=(-(r * torch.exp(-s.detach())) / 3).tolist(),
                ds_main=((1 - r ** 2 * torch.exp(-s.detach())) / 6).tolist(),
                s_opt=torch.log(r ** 2).tolist() if bool((r != 0).all()) else None)
R["ex3"] = exemple([0.5, -1.0, 2.0], [0.3, -0.6, 0.5], [-1.0, 0.0, 0.5])
R["ex3_finir"] = exemple([1.0, 0.0, -0.5], [0.6, 0.2, -0.5], [0.0, -1.0, 1.0])
R["ex3"]["ecart_main_autograd"] = max(
    max(abs(a - b) for a, b in zip(R["ex3"]["dmu"], R["ex3"]["dmu_main"])),
    max(abs(a - b) for a, b in zip(R["ex3"]["ds"], R["ex3"]["ds_main"])))

# ---------- oracle : notre perte contre torch.nn.GaussianNLLLoss, sur un paquet reel
m0 = E.creer_membre(0)
X32 = torch.as_tensor(Ua[:32], dtype=E.DTYPE); t32 = torch.as_tensor(ta[:32], dtype=E.DTYPE)
with torch.no_grad():
    S = m0(X32)
    j_main = float(E.nll_gaussienne(S[:, 0], S[:, 1], t32).mean())
    j_ref = float(torch.nn.GaussianNLLLoss(reduction="mean")(S[:, 0], t32, torch.exp(S[:, 1])))
R["oracle"] = dict(j_main=j_main, j_ref=j_ref, ecart=abs(j_main - j_ref))

# ---------- naif 1 : la tete 2 lue comme sigma^2 brut
with torch.no_grad():
    S_all = m0(torch.as_tensor(Ua, dtype=E.DTYPE))
v_brut = S_all[:, 1]
J_brut = 0.5 * torch.log(v_brut) + 0.5 * (torch.as_tensor(ta) - S_all[:, 0]) ** 2 / v_brut
R["brut"] = dict(frac_neg=float((v_brut < 0).double().mean()), n_nan=int(torch.isnan(J_brut).sum()),
                 J_moy_nan=bool(torch.isnan(J_brut.mean())), N=len(ta))

# pentes en v = sigma^2 contre en s = log sigma^2, a residu fixe r = 0,1
r0 = 0.1
pentes = []
for v in [1.0, 1e-1, 1e-2, 1e-3, 1e-4]:
    dv = 0.5 / v - 0.5 * r0 ** 2 / v ** 2
    ds = 0.5 - 0.5 * r0 ** 2 / v
    pentes.append(dict(v=v, dJdv=dv, dJds=ds, d2v=-0.5 / v ** 2 + r0 ** 2 / v ** 3, d2s=0.5 * r0 ** 2 / v))
R["pentes"] = dict(r=r0, table=pentes)

# ---------- naif 2 : cible (N_b, 1) au lieu de (N_b,) -- la diffusion fabrique une matrice N_b x N_b
with torch.no_grad():
    mu32, s32 = S[:, 0], S[:, 1]
    bon = 0.5 * s32 + 0.5 * (t32 - mu32) ** 2 * torch.exp(-s32)
    faux = 0.5 * s32 + 0.5 * (t32.reshape(-1, 1) - mu32) ** 2 * torch.exp(-s32)
R["forme"] = dict(forme_bon=list(bon.shape), forme_faux=list(faux.shape),
                  J_bon=float(bon.mean()), J_faux=float(faux.mean()))

def entrainer_faux(membre, n_epoques, lr=1e-3):
    """La meme boucle, SANS assertions et avec la cible en colonne : l'erreur silencieuse."""
    opt = torch.optim.Adam(membre.parameters(), lr=lr)
    ch = E.paquets(Ua, ta, 32, 0)
    for _ in range(n_epoques):
        for X, t in ch:
            opt.zero_grad(); Sx = membre(X)
            J = (0.5 * Sx[:, 1] + 0.5 * (t.reshape(-1, 1) - Sx[:, 0]) ** 2 * torch.exp(-Sx[:, 1])).mean()
            J.backward(); opt.step()

U0, f0 = d["test_S0_U"], d["test_S0_y"]
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))
m_f = E.creer_membre(0); entrainer_faux(m_f, 400)
mu_f, sg_f = E.predire_hz(m_f, U0, y_bar, sigma_y)
m_b = E.creer_membre(0); E.entrainer(m_b, Ua, ta, Uv, tv, n_epoques=400, patience=10 ** 9)
mu_b, sg_b = E.predire_hz(m_b, U0, y_bar, sigma_y)
R["forme"].update(rmse_faux=rmse(mu_f - f0), rmse_bon=rmse(mu_b - f0), ec_S0=float(f0.std()),
                  sig_med_faux=float(np.median(sg_f)), sig_med_bon=float(np.median(sg_b)))

# ---------- naif 3 : oublier zero_grad -- les pentes s'additionnent d'un pas a l'autre
m_z = E.creer_membre(0)
Xb, tb = X32, t32
norms = []
for k in range(1, 6):
    Sx = m_z(Xb); J = E.nll_gaussienne(Sx[:, 0], Sx[:, 1], tb).mean(); J.backward()
    norms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in m_z.parameters()))))
R["zero_grad"] = dict(normes=norms)
m_z = E.creer_membre(0)
rz = E.entrainer(m_z, Ua, ta, Uv, tv, n_epoques=400, patience=10 ** 9, oublier_zero_grad=True)
R["zero_grad"]["val"] = rz["hist"]["val"]

# ---------- naif 4 : cibles en Hz, sans centrer-reduire
m_h = E.creer_membre(0)
rh = E.entrainer(m_h, Ua, ya, Uv, yv, n_epoques=400, patience=10 ** 9)
mu_h, _ = E.predire_hz(m_h, U0, 0.0, 1.0)
R["brut_hz"] = dict(val0=rh["hist"]["val"][0], val_fin=rh["hist"]["val"][-1], rmse=rmse(mu_h - f0),
                    rmse_bon=R["forme"]["rmse_bon"])

# ---------- balayage du taux d'apprentissage, 400 epoques sans arret anticipe
R["lr"] = {}
for lr in (1e-4, 1e-3, 1e-2, 1e-1):
    m = E.creer_membre(0)
    r = E.entrainer(m, Ua, ta, Uv, tv, lr=lr, n_epoques=400, patience=10 ** 9)
    h = r["hist"]
    R["lr"][f"{lr:g}"] = dict(app=h["app"], val=h["val"], diverge=r["diverge"], min_val=min(h["val"]),
                              ec_fin=float(np.std(h["val"][-50:])), fin=h["val"][-1],
                              n_hausses=int(sum(1 for a, b in zip(h["val"][:-1], h["val"][1:]) if b > a + 0.5)))

# ---------- Adam a la main contre torch.optim.Adam, 20 pas sur le meme paquet
def adam_main(membre, n_pas, lr=1e-3, bG=0.9, bV=0.999, eA=1e-8):
    params = list(membre.parameters())
    G = [torch.zeros_like(p) for p in params]; V = [torch.zeros_like(p) for p in params]
    for tau in range(1, n_pas + 1):
        for p in params: p.grad = None
        Sx = membre(X32); J = E.nll_gaussienne(Sx[:, 0], Sx[:, 1], t32).mean(); J.backward()
        with torch.no_grad():
            for p, Gp, Vp in zip(params, G, V):
                g = p.grad
                Gp.mul_(bG).add_((1 - bG) * g)
                Vp.mul_(bV).add_((1 - bV) * g * g)
                Gc = Gp / (1 - bG ** tau); Vc = Vp / (1 - bV ** tau)
                p.sub_(lr * Gc / (torch.sqrt(Vc) + eA))
    return torch.cat([p.detach().reshape(-1) for p in params])
ma, mt = E.creer_membre(0), E.creer_membre(0)
wa = adam_main(ma, 20)
opt = torch.optim.Adam(mt.parameters(), lr=1e-3)
for _ in range(20):
    opt.zero_grad(); Sx = mt(X32); E.nll_gaussienne(Sx[:, 0], Sx[:, 1], t32).mean().backward(); opt.step()
wt = torch.cat([p.detach().reshape(-1) for p in mt.parameters()])
w0 = torch.cat([p.detach().reshape(-1) for p in E.creer_membre(0).parameters()])
R["adam"] = dict(ecart=float((wa - wt).abs().max()), deplacement=float((wt - w0).abs().max()),
                 pas1_max=None)
# premier pas : chaque poids bouge d'environ lr (correction de biais)
m1 = E.creer_membre(0); o1 = torch.optim.Adam(m1.parameters(), lr=1e-3)
o1.zero_grad(); Sx = m1(X32); E.nll_gaussienne(Sx[:, 0], Sx[:, 1], t32).mean().backward(); o1.step()
dw = (torch.cat([p.detach().reshape(-1) for p in m1.parameters()]) - w0).abs()
R["adam"].update(pas1_max=float(dw.max()), pas1_med=float(dw.median()))

# ---------- l'entrainement retenu, et les 5 graines (etape f)
R["graines"] = []
etat0 = None
for g in range(5):
    m = E.creer_membre(g); t0 = time.perf_counter()
    r = E.entrainer(m, Ua, ta, Uv, tv, lr=1e-3, taille=32, n_epoques=3000, patience=200, graine=g)
    duree = time.perf_counter() - t0
    out = dict(graine=g, n_epoques=r["n_epoques"], epoque=r["epoque_meilleure"], val=r["val_meilleure"],
               app=r["hist"]["app"][r["epoque_meilleure"]], diverge=r["diverge"], n_pas=r["n_pas"],
               duree_s=duree, decroit_50=bool(r["hist"]["app"][49] < r["hist"]["app"][0]))
    smin = []
    for k in range(4):
        Uk, fk = d[f"test_S{k}_U"], d[f"test_S{k}_y"]
        mu, sg = E.predire_hz(m, Uk, y_bar, sigma_y)
        out[f"rmse_S{k}"] = rmse(mu - fk)
        out[f"cov_S{k}"] = float(np.mean(np.abs(mu - fk) <= 1.96 * sg))
        out[f"sig_med_S{k}"] = float(np.median(sg))
        smin.append(float(sg.min()))
    out["sig_min"] = min(smin)
    R["graines"].append(out)
    if g == 0:
        R["courbes0"] = dict(app=r["hist"]["app"], val=r["hist"]["val"], epoque=r["epoque_meilleure"])
        etat0 = m
# les pics de la courbe de validation : une hausse de plus de 1 d'une epoque a la suivante
h0 = np.array(R["courbes0"]["val"])
R["pics"] = dict(n=int(np.sum(h0[1:] > h0[:-1] + 1.0)), n_epoques=len(h0),
                 sig_med_reduit=R["graines"][0]["sig_med_S0"] / sigma_y)
R["pics"]["gain"] = 1.0 / R["pics"]["sig_med_reduit"] ** 2
m = E.creer_membre(0)
r = E.entrainer(m, Ua, ta, Uv, tv, lr=3e-4, taille=32, n_epoques=4000, patience=300, graine=0)
h = np.array(r["hist"]["val"])
mu, sg = E.predire_hz(m, U0, y_bar, sigma_y)
R["pics"]["lr3e-4"] = dict(n=int(np.sum(h[1:] > h[:-1] + 1.0)), n_epoques=len(h), val=r["val_meilleure"],
                           rmse_S0=rmse(mu - f0), cov_S0=float(np.mean(np.abs(mu - f0) <= 1.96 * sg)))
# coupe u2 = u3 = u4 = 0 (graine 0)
c = np.linspace(-1.0, 1.0, 101)
Uc = np.column_stack([c, np.zeros((len(c), 3))])
fc = B.f1_batch(P.vers_simulateur(Uc))            # meme chemin que doe.evaluer : unites SI
muc, sgc = E.predire_hz(etat0, Uc, y_bar, sigma_y)
R["coupe"] = dict(u1=c.tolist(), f=fc.tolist(), mu=muc.tolist(), sig=sgc.tolist(),
                  sig_min=float(sgc.min()), sig_max=float(sgc.max()),
                  u1_sigmax=float(c[np.argmax(sgc)]), err_max=float(np.max(np.abs(muc - fc))))
# l'equilibre sur les points de test S0 : sigma predit contre erreur reelle
mu0, sg0 = E.predire_hz(etat0, U0, y_bar, sigma_y)
err0 = np.abs(mu0 - f0)
rang = lambda a: np.argsort(np.argsort(a))
R["equilibre"] = dict(spearman=float(np.corrcoef(rang(sg0), rang(err0))[0, 1]),
                      rapport_med=float(np.median(err0 / sg0)),
                      err=err0.tolist(), sig=sg0.tolist())
R["torch"] = torch.__version__

json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "l14_chiffres.json", "w"), indent=1)
print("ok")
