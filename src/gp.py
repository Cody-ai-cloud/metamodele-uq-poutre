"""src/gp.py (lots L8 + L9 + L10 + L11) : noyau Matern 5/2 ARD, covariance, prediction, log-vraisemblance marginale
et son gradient analytique.

L8 : noyau, K_sigma, prediction (formules de la spec section 4). Graines : entiers litteraux.
L9 : np.linalg.solve remplace par Cholesky (src/cholesky.py) ; ajout de la log-vraisemblance marginale.
     Aucune inversion explicite.
L10 : gradient analytique de L par rapport a eta = (log sigma_f, log ell_1..4, log sigma_n) (R&W eq. 5.9 p. 114).
     Une seule factorisation de Cholesky sert a la valeur et aux six pentes. K_sigma^-1 est formee ici, par
     substitutions sur L (chol_solve), parce que l'equation 5.9 en a besoin case par case.
L11 : maximisation de L par L-BFGS-B avec ce gradient, cinq departs, et on garde la meilleure L.

Le processus en cinq verbes :
  ASSEMBLER  K_sigma = K + (sigma_n^2 + eps) I          (fit)
  FACTORISER K_sigma = L L^T                            (fit)
  RESOUDRE   zeta = L^-1 y, alpha = L^-T zeta           (fit)  ;  V = L^-1 K_star  (predict)
  SOMMER     log|K_sigma| = 2 sum log L_ii              (lml_terms)
  PREDIRE    mu = K_star^T alpha, var = sigma_f^2 - sum V^2 ;  L = -(T1 + T2 + T3)
"""
import numpy as np

from cholesky import back_sub_T, chol_solve, factor, forward_sub, logdet_from_chol

JITTER_REL = 1e-6          # epsilon = JITTER_REL * tr(K) / N  (spec section 4)
SQ5 = np.sqrt(5.0)


def matern52_ard(A, B, ell, sigma_f):
    """k(a_i, b_k) pour deux jeux de points. A (Na, D), B (Nb, D), ell (D,), sigma_f scalaire -> (Na, Nb)."""
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[1] == ell.shape[0]
    d = (A[:, None, :] - B[None, :, :]) / ell        # (Na, Nb, D) : ecarts divises par ell_j
    r = np.sqrt(np.sum(d * d, axis=2))               # (Na, Nb) : distance reduite
    a = np.sqrt(5.0) * r
    return sigma_f ** 2 * (1.0 + a + a * a / 3.0) * np.exp(-a)    # 5 r^2 / 3 = a^2 / 3


def build_K_sigma(X, ell, sigma_f, sigma_n, jitter_rel=JITTER_REL):
    """ASSEMBLER : K_sigma = K + (sigma_n^2 + eps) I, eps = jitter_rel * tr(K)/N (relatif, jamais absolu).
    Renvoie (K_sigma (N, N), eps)."""
    N = X.shape[0]
    K = matern52_ard(X, X, np.asarray(ell, float), sigma_f)               # (N, N)
    assert np.allclose(K, K.T, rtol=0, atol=1e-12)
    eps = jitter_rel * np.trace(K) / N                                     # = jitter_rel * sigma_f^2
    return K + (sigma_n ** 2 + eps) * np.eye(N), eps


def lml_terms(L, y):
    """Les trois morceaux de L = -(T1 + T2 + T3), comptes positivement (eq. 5.4 de la page L9).
    T1 = 1/2 ||zeta||^2 (ajustement), T2 = sum log L_ii (complexite, signe libre), T3 = N/2 log 2 pi."""
    z = forward_sub(L, y)                                                  # (N,)  descente
    T1 = 0.5 * z @ z                                                       # = 1/2 y^T K_sigma^-1 y (identite 4.7)
    T2 = 0.5 * logdet_from_chol(L)                                         # = 1/2 log|K_sigma|
    T3 = 0.5 * len(y) * np.log(2.0 * np.pi)
    return T1, T2, T3


def log_marginal_likelihood(X, yc, ell, sigma_f, sigma_n, jitter_rel=JITTER_REL):
    """L(psi) sur des sorties DEJA centrees-reduites yc. C'est la fonction que L10 derivera et L11 maximisera.
    Leve cholesky.NotPositiveDefinite si K_sigma n'est pas definie positive a la precision machine."""
    Ks, _ = build_K_sigma(X, ell, sigma_f, sigma_n, jitter_rel)
    return -sum(lml_terms(factor(Ks), yc))


class GP:
    def __init__(self, ell, sigma_f, sigma_n):
        self.ell, self.sigma_f, self.sigma_n = np.asarray(ell, float), float(sigma_f), float(sigma_n)

    def fit(self, X, y):
        assert X.ndim == 2 and y.shape == (X.shape[0],)
        self.X, self.ybar, self.sy = X, y.mean(), y.std()        # ddof = 0
        self.yc = (y - self.ybar) / self.sy                      # (N,) centre-reduit
        self.Ksig, self.eps = build_K_sigma(X, self.ell, self.sigma_f, self.sigma_n)   # ASSEMBLER (N, N)
        self.L = factor(self.Ksig)                               # FACTORISER (N, N) triangulaire inferieure
        self.zeta = forward_sub(self.L, self.yc)                 # RESOUDRE 1 : L zeta = yc      (N,)
        self.alpha = back_sub_T(self.L, self.zeta)               # RESOUDRE 2 : L^T alpha = zeta (N,)
        return self

    def predict(self, Xs):
        assert Xs.ndim == 2 and Xs.shape[1] == self.X.shape[1]
        Kx = matern52_ard(self.X, Xs, self.ell, self.sigma_f)    # (N, Ns)
        mu_c = Kx.T @ self.alpha                                 # (Ns,)  PREDIRE moyenne
        V = forward_sub(self.L, Kx)                              # (N, Ns) RESOUDRE 3 : L V = K_star
        var_c = self.sigma_f ** 2 - np.sum(V * V, axis=0)        # (Ns,)  k** - v^T v
        var_c = np.maximum(var_c, 0.0)                           # arrondi : jamais de variance negative
        return self.ybar + self.sy * mu_c, self.sy ** 2 * var_c

    def lml_terms(self):
        """(T1, T2, T3) sur yc. T1 reutilise zeta deja calcule dans fit."""
        return 0.5 * self.zeta @ self.zeta, 0.5 * logdet_from_chol(self.L), 0.5 * len(self.yc) * np.log(2.0 * np.pi)

    def log_marginal_likelihood(self):
        """L = -(T1 + T2 + T3) sur les sorties centrees-reduites (meme convention que scikit-learn normalize_y=True)."""
        return -sum(self.lml_terms())


# =================================================================== L10 : gradient analytique
# Vecteur optimise : eta = (log sigma_f, log ell_1, ..., log ell_4, log sigma_n), shape (6,).
# Les pentes sont prises par rapport aux LOGARITHMES (page L10, demonstration D1).

def unpack(eta):
    """eta (6,) -> ell (4,), sigma_f, sigma_n : dans l'ordre des arguments des fonctions L8."""
    eta = np.asarray(eta, float)
    assert eta.shape == (6,), eta.shape
    return np.exp(eta[1:5]), float(np.exp(eta[0])), float(np.exp(eta[5]))


def lml_eta(eta, X, yc, jitter_rel=JITTER_REL):
    """L(eta) seule, sans gradient : c'est la fonction que les differences finies appellent (tests/test_gradients.py).
    Elle partage l'assemblage et la factorisation avec lml_and_grad (verifies contre scikit-learn en L8 et L9),
    mais rien de la partie gradient : ni Xi, ni les matrices dK, ni les traces."""
    ell, sf, sn = unpack(eta)
    return log_marginal_likelihood(X, yc, ell, sf, sn, jitter_rel)


def dmatern52_dlogell(A, B, ell, sigma_f, j):
    """ell_j * dk/d ell_j = (5/3) sigma_f^2 (1 + sqrt5 r) exp(-sqrt5 r) (Delta_j / ell_j)^2   (demonstration D2).
    Le facteur r de dk/dr s'annule avec le 1/r de dr/d ell_j : aucune division, valable en r = 0.
    A (Na, D), B (Nb, D) -> (Na, Nb)."""
    d = (A[:, None, :] - B[None, :, :]) / ell        # (Na, Nb, D) : Delta_j / ell_j
    a = SQ5 * np.sqrt(np.sum(d * d, axis=2))         # (Na, Nb)    : sqrt5 r
    return (5.0 / 3.0) * sigma_f ** 2 * (1.0 + a) * np.exp(-a) * d[:, :, j] ** 2


def kernel_gradients(X, eta, jitter_rel=JITTER_REL):
    """Les six matrices dK_sigma/d eta_a, chacune (N, N), dans l'ordre de eta (demonstrations D1 et D2)."""
    ell, sf, sn = unpack(eta)
    N = X.shape[0]
    I = np.eye(N)
    K = matern52_ard(X, X, ell, sf)                                    # (N, N), proportionnelle a sigma_f^2
    eps = jitter_rel * np.trace(K) / N                                 # = jitter_rel sigma_f^2 : depend de sigma_f
    grads = [2.0 * K + 2.0 * eps * I]                                  # d/d log sigma_f
    for j in range(X.shape[1]):
        grads.append(dmatern52_dlogell(X, X, ell, sf, j))             # d/d log ell_j
    grads.append(2.0 * sn ** 2 * I)                                    # d(sigma_n^2)/d log sigma_n = 2 sigma_n^2
    return grads


def lml_and_grad(eta, X, yc, jitter_rel=JITTER_REL):
    """(L, dL/d eta) avec dL/d eta_a = 1/2 tr[(alpha alpha^T - K_sigma^-1) dK_sigma/d eta_a]  (R&W eq. 5.9).
    Une factorisation (O(N^3)), puis O(N^2) par hyperparametre."""
    ell, sf, sn = unpack(eta)
    N = len(yc)
    Ks, _ = build_K_sigma(X, ell, sf, sn, jitter_rel)                  # ASSEMBLER (N, N)
    L = factor(Ks)                                                     # FACTORISER (N, N)
    val = -sum(lml_terms(L, yc))                                       # SOMMER : la valeur de L
    alpha = chol_solve(L, yc)                                          # (N,)
    Kinv = chol_solve(L, np.eye(N))                                    # (N, N) par substitutions, pas np.linalg.inv
    Xi = np.outer(alpha, alpha) - Kinv                                 # (N, N), commune aux six pentes
    # tr(Xi dK) = sum_pq Xi_pq dK_qp = sum_pq Xi_pq dK_pq car dK est symetrique (R&W note 5 p. 114)
    g = np.array([0.5 * np.sum(Xi * dK) for dK in kernel_gradients(X, eta, jitter_rel)])
    return val, g


def neg_lml_and_grad(eta, X, yc, jitter_rel=JITTER_REL):
    """Ce que scipy.optimize.minimize attend (lot L11) : (-L, -dL/d eta)."""
    v, g = lml_and_grad(eta, X, yc, jitter_rel)
    return -v, -g


# =================================================================== L11 : optimisation des hyperparametres
# Cinq verbes : TIRER (des departs) -> MONTER (L-BFGS-B sur -L) -> GARDER (la plus grande L)
#               -> COMPARER (scikit-learn : tests/test_optim.py, tools/compare_sklearn.py)
#               -> SAUVER (tools/train_all.py).
# Tout se passe en coordonnees logarithmiques eta = log psi, psi = (sigma_f, ell_1..4, sigma_n).
from scipy.optimize import minimize

PSI_MIN = np.array([1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-4])     # boite de recherche (page L11, section 2.1)
PSI_MAX = np.array([1e2, 1e3, 1e3, 1e3, 1e3, 1.0])
BOUNDS = list(zip(np.log(PSI_MIN), np.log(PSI_MAX)))         # 6 couples (bas, haut) sur eta
START_MIN = np.array([0.5, 0.2, 0.2, 0.2, 0.2, 0.05])        # domaine des departs : plus etroit que la boite,
START_MAX = np.array([5.0, 20.0, 20.0, 20.0, 20.0, 0.5])     # sigma_n jamais minuscule au depart (page L11, 4.4)
OPTIONS = dict(ftol=1e-15, gtol=1e-8, maxiter=3000)          # resserrees : par defaut, 1e-4 d'ecart entre departs


def draw_starts(n_starts, seed):
    """TIRER : (n_starts, 6) points eta, uniformes en logarithme dans le domaine des departs."""
    rng = np.random.default_rng(seed)
    return rng.uniform(np.log(START_MIN), np.log(START_MAX), size=(n_starts, 6))


def climb(eta0, X, yc, jitter_rel=JITTER_REL, options=OPTIONS):
    """MONTER : une montee L-BFGS-B depuis eta0 (6,). minimize cherche un minimum : on lui donne -L et -dL.
    jac=True : la fonction renvoie le couple (valeur, gradient), une seule factorisation pour les deux."""
    return minimize(neg_lml_and_grad, eta0, args=(X, yc, jitter_rel), jac=True,
                    method="L-BFGS-B", bounds=BOUNDS, options=options)


def active_bounds(eta, tol=1e-9):
    """(6,) entiers : -1 si eta_a est colle a sa borne basse, +1 a sa borne haute, 0 si libre."""
    lo, hi = np.array(BOUNDS).T
    return np.where(np.abs(eta - lo) < tol, -1, np.where(np.abs(eta - hi) < tol, 1, 0))


def fit_hyperparams(X, yc, n_starts=5, seed=0, jitter_rel=JITTER_REL, options=OPTIONS):
    """TIRER, MONTER, GARDER. X (N, 4), yc (N,) centre-reduit.
    Renvoie un dict : eta (6,), psi (6,), lml, bornes actives (6,), et le detail des n_starts montees."""
    runs = []
    for eta0 in draw_starts(n_starts, seed):                                # TIRER
        try:
            r = climb(eta0, X, yc, jitter_rel, options)                     # MONTER
            runs.append(dict(eta0=eta0, eta=r.x, lml=-r.fun, nfev=int(r.nfev), nit=int(r.nit),
                             message=str(r.message)))
        except Exception as e:              # Cholesky impossible en route : cette montee est perdue, pas le jeu
            runs.append(dict(eta0=eta0, eta=None, lml=-np.inf, nfev=0, nit=0, message=repr(e)))
    best = max(runs, key=lambda d: d["lml"])                                # GARDER : la plus grande L
    if not np.isfinite(best["lml"]):
        raise RuntimeError("aucune des montees n'a abouti")
    return dict(eta=best["eta"], psi=np.exp(best["eta"]), lml=best["lml"],
                bounds=active_bounds(best["eta"]), runs=runs)
