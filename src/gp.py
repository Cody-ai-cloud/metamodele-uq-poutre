"""src/gp.py (lots L8 + L9) : noyau Matern 5/2 ARD, covariance, prediction et log-vraisemblance marginale.

L8 : noyau, K_sigma, prediction (formules de la spec section 4). Graines : entiers litteraux.
L9 : np.linalg.solve remplace par Cholesky (src/cholesky.py) ; ajout de la log-vraisemblance marginale.
     Aucune inversion explicite.

Le processus en cinq verbes :
  ASSEMBLER  K_sigma = K + (sigma_n^2 + eps) I          (fit)
  FACTORISER K_sigma = L L^T                            (fit)
  RESOUDRE   zeta = L^-1 y, alpha = L^-T zeta           (fit)  ;  V = L^-1 K_star  (predict)
  SOMMER     log|K_sigma| = 2 sum log L_ii              (lml_terms)
  PREDIRE    mu = K_star^T alpha, var = sigma_f^2 - sum V^2 ;  L = -(T1 + T2 + T3)
"""
import numpy as np

from cholesky import back_sub_T, factor, forward_sub, logdet_from_chol

JITTER_REL = 1e-6          # epsilon = JITTER_REL * tr(K) / N  (spec section 4)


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
