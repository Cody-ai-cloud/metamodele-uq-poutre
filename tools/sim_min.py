"""tools/sim_min.py (lot L9) : le processus L9 de bout en bout, en petit, sur TON simulateur.

Lancer depuis la racine :  python tools/sim_min.py

Ce que fait le script, dans l'ordre :
  0. controle croise : un mini-simulateur ecrit independamment (40 lignes, ci-dessous) contre src/beam_fem.py ;
  1. plan d'experience : N = 30 points LHS (src/doe.py), evalues par src/beam_fem.py ;
  2. les cinq verbes du lot L9 sur ces 30 points : ASSEMBLER, FACTORISER, RESOUDRE, SOMMER, PREDIRE ;
  3. prediction sur 5 points neufs, comparee a la vraie valeur du simulateur ;
  4. un echec volontaire de Cholesky (point duplique, sans bruit) puis sa reparation par le jitter.
Rien n'est ecrit sur le disque. Graines : entiers litteraux.
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

import numpy as np
from scipy.linalg import eigh

import cholesky as C
import gp as G
from beam_fem import f1_batch
from doe import CENTRE, DEMI, lhs, vers_simulateur

ELL, SF, SN = np.array([1.5, 1.0, 3.0, 0.8]), 1.0, 0.05     # hyperparametres fixes (l'optimisation est L11)


# ---------------------------------------------------------------- 0. mini-simulateur independant (oracle)
def f1_mini(u, n_e=20, L_b=0.300, b=0.030, rho=2780.0):
    """Poutre Euler-Bernoulli, ressort de rotation k_theta a l'encastrement, masse m_p en bout.
    Ecrit sans regarder beam_fem.py : s'il donne la meme chose, les deux sont probablement justes."""
    log_k, t_mm, E_gpa, mp = CENTRE + DEMI * np.asarray(u, float)
    k_theta, t, E = 10.0 ** log_k, t_mm * 1e-3, E_gpa * 1e9
    EI, rA, l = E * b * t ** 3 / 12.0, rho * b * t, L_b / n_e
    Ke = EI / l ** 3 * np.array([[12, 6 * l, -12, 6 * l], [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                                 [-12, -6 * l, 12, -6 * l], [6 * l, 2 * l * l, -6 * l, 4 * l * l]])
    Me = rA * l / 420.0 * np.array([[156, 22 * l, 54, -13 * l], [22 * l, 4 * l * l, 13 * l, -3 * l * l],
                                    [54, 13 * l, 156, -22 * l], [-13 * l, -3 * l * l, -22 * l, 4 * l * l]])
    nd = 2 * (n_e + 1)
    K, M = np.zeros((nd, nd)), np.zeros((nd, nd))
    for e in range(n_e):
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += Ke
        M[s, s] += Me
    K[1, 1] += k_theta                 # ressort sur la rotation du noeud 1
    M[nd - 2, nd - 2] += mp            # masse sur la fleche du dernier noeud
    K, M = K[1:, 1:], M[1:, 1:]        # fleche du noeud 1 bloquee
    return np.sqrt(eigh(K, M, eigvals_only=True)[0]) / (2 * np.pi)


def titre(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


titre("0. Controle croise : mini-simulateur independant contre src/beam_fem.py")
Uc = lhs(20, graine=7)                                                    # (20, 4)
f_depot = f1_batch(vers_simulateur(Uc))                                   # (20,) Hz
f_mini = np.array([f1_mini(u) for u in Uc])
ecart = np.max(np.abs(f_mini - f_depot) / f_depot)
print(f"20 points LHS : f1 de {f_depot.min():.2f} a {f_depot.max():.2f} Hz ; ecart relatif max = {ecart:.1e}")
print("  -> les deux codes s'accordent" if ecart < 1e-6 else "  -> DESACCORD : a examiner avant de continuer")
print("  (pas 1e-15 : la plus petite valeur propre de K phi = w^2 M phi est calculee a eta x cond pres,")
print("   et le ressort k_theta jusqu'a 1e5 N.m/rad rend le probleme mal conditionne ; seuil 1e-6)")

titre("1. Plan d'experience : N = 30 points LHS, evalues par beam_fem")
U = lhs(30, graine=11)                                                    # (30, 4)
y = f1_batch(vers_simulateur(U))                                          # (30,) Hz
print(f"U {U.shape}, y {y.shape} ; f1 moyenne {y.mean():.3f} Hz, ecart-type {y.std():.3f} Hz")

titre("2. Les cinq verbes du lot L9")
g = G.GP(ELL, SF, SN).fit(U, y)                                           # fait 1 a 3 en interne
print(f"ASSEMBLER   K_sigma {g.Ksig.shape}, eps = {g.eps:.1e} (= 1e-6 * sigma_f^2)")
w = np.linalg.eigvalsh(g.Ksig)
print(f"            valeurs propres {w[0]:.2e} .. {w[-1]:.2e}, cond = {w[-1] / w[0]:.2e}"
      f"  (borne 6.3 : {1 + 30 * SF ** 2 / (SN ** 2 + g.eps):.2e})")
print(f"FACTORISER  L {g.L.shape}, triangulaire inferieure : {np.all(np.triu(g.L, 1) == 0)} ;"
      f" ||L L^T - K_sigma|| = {np.max(np.abs(g.L @ g.L.T - g.Ksig)):.1e}")
print(f"            diagonale : L_11 = {g.L[0, 0]:.4f}, min L_ii = {np.diag(g.L).min():.4f}"
      f" (plancher 6.4 : sqrt(delta) = {np.sqrt(SN ** 2 + g.eps):.4f})")
print(f"RESOUDRE    zeta {g.zeta.shape}, alpha {g.alpha.shape} ; residu ||K_sigma alpha - y|| = "
      f"{np.max(np.abs(g.Ksig @ g.alpha - g.yc)):.1e}")
T1, T2, T3 = g.lml_terms()
print(f"SOMMER      log|K_sigma| = 2 sum log L_ii = {2 * T2:.4f}  (numpy slogdet : {np.linalg.slogdet(g.Ksig)[1]:.4f})")
print(f"            L = -(T1 + T2 + T3) = -({T1:.3f} + ({T2:.3f}) + {T3:.3f}) = {g.log_marginal_likelihood():.4f}")

titre("3. PREDIRE sur 5 points neufs, contre le simulateur")
Us = lhs(5, graine=99)                                                    # (5, 4)
mu, var = g.predict(Us)
vrai = f1_batch(vers_simulateur(Us))
print(" point   vrai (Hz)   mu (Hz)   sigma (Hz)   ecart/sigma")
for k in range(5):
    s = np.sqrt(var[k])
    print(f"  {k + 1}    {vrai[k]:9.3f}  {mu[k]:9.3f}  {s:10.3f}   {(vrai[k] - mu[k]) / s:+8.2f}")
print("  (ecart/sigma entre -2 et +2 : l'incertitude annoncee couvre l'erreur ; 5 points ne prouvent rien,")
print("   la calibration se mesure sur les 800 points de test aux lots suivants)")

titre("4. Echec volontaire : point duplique, sigma_n = 0, sans jitter")
Ud = np.vstack([U, U[:1]])                                                # (31, 4) : le point 1 deux fois
K = G.matern52_ard(Ud, Ud, ELL, SF)
try:
    C.factor(K)
except C.NotPositiveDefinite as e:
    print("Cholesky refuse :", e)
d = C.diagnose(K)
print(f"diagnose : tau_min = {d['eig_min']:.1e}, tau_max = {d['eig_max']:.2f}, ligne fautive (Python) = {d['first_bad_row']}")
Ks, eps = G.build_K_sigma(Ud, ELL, SF, 0.0)
L = C.factor(Ks)
print(f"avec jitter relatif eps = {eps:.1e} : factorisation OK, min L_ii^2 = {np.min(np.diag(L)) ** 2:.2e} >= eps")
