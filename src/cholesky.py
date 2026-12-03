"""src/cholesky.py (lot L9) : factorisation de Cholesky, substitutions, log-determinant. Aucune inversion explicite.

Algebre lineaire pure : ce module ne connait ni le noyau ni le processus gaussien (ils sont dans gp.py).
Shapes : A (N, N) symetrique definie positive ; L (N, N) triangulaire inferieure ; b (N,) ou (N, Ns).
Equations (numeros de la page de cours L9) :
  (3.2) g_i = A_ii - sum_{q<i} L_iq^2,   L_ii = sqrt(g_i)
  (3.3) L_ij = (A_ij - sum_{q<j} L_iq L_jq) / L_jj          pour j < i
  (4.1) descente   L z = b
  (4.2) remontee   L^T x = z
  (5.2) log|A| = 2 sum_i log L_ii
Sources : R&W alg. 2.1 p. 19, eq. (A.17) p. 202, eq. (A.18) p. 203.
"""
import numpy as np
from scipy.linalg import LinAlgError, cholesky


class NotPositiveDefinite(Exception):
    """Cholesky impossible : le radicande g_i (eq. 3.2) n'est pas strictement positif."""

    def __init__(self, i, g):
        super().__init__(f"radicande g_{i + 1} = {g:.3e} <= 0 : la matrice n'est pas definie positive "
                         f"(a la precision machine) a partir de la ligne {i + 1} (indice {i} en Python)")
        self.index, self.g = i, g


# ---------------------------------------------------------------- FACTORISER
def cholesky_lower(A):
    """A = L L^T ecrit a la main, ligne par ligne (eq. 3.2 et 3.3). Sert a enseigner et a localiser un echec."""
    N = A.shape[0]
    L = np.zeros_like(A, dtype=float)
    for i in range(N):
        for j in range(i):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]           # eq. 3.3
        g = A[i, i] - L[i, :i] @ L[i, :i]                                  # eq. 3.2 : radicande
        if not g > 0.0:                                                    # attrape aussi g = 0 et NaN
            raise NotPositiveDefinite(i, g)
        L[i, i] = np.sqrt(g)
    return L


def factor(A):
    """Version de production : LAPACK via scipy (lower=True : scipy renvoie la SUPERIEURE par defaut).
    En cas d'echec, relance la version a la main pour dire a quelle ligne."""
    try:
        return cholesky(A, lower=True)
    except LinAlgError:
        cholesky_lower(A)          # leve NotPositiveDefinite avec la ligne fautive
        raise                      # (cas limite : LAPACK echoue mais pas la boucle) -> erreur d'origine


# ---------------------------------------------------------------- RESOUDRE
def forward_sub(L, b):
    """Resout L z = b (eq. 4.1). b : (N,) ou (N, Ns). Cout N(N-1)/2 mult.-add. par colonne."""
    z = np.zeros_like(b, dtype=float)
    for i in range(L.shape[0]):
        z[i] = (b[i] - L[i, :i] @ z[:i]) / L[i, i]
    return z


def back_sub_T(L, z):
    """Resout L^T x = z (eq. 4.2) en lisant L par colonnes : L^T n'est jamais forme."""
    x = np.zeros_like(z, dtype=float)
    for i in range(L.shape[0] - 1, -1, -1):
        x[i] = (z[i] - L[i + 1:, i] @ x[i + 1:]) / L[i, i]
    return x


def chol_solve(L, b):
    """x = A^{-1} b = L^T \\ (L \\ b) (notation de R&W p. 202), sans former d'inverse."""
    return back_sub_T(L, forward_sub(L, b))


# ---------------------------------------------------------------- SOMMER
def logdet_from_chol(L):
    """log|A| = 2 sum_i log L_ii (eq. 5.2 ; R&W A.18 p. 203). Ne deborde pas, contrairement a det(A)."""
    return 2.0 * np.log(np.diag(L)).sum()


# ---------------------------------------------------------------- DIAGNOSTIQUER
def diagnose(A):
    """Que regarder quand Cholesky echoue : valeurs propres extremes, conditionnement, premiere ligne fautive."""
    w = np.linalg.eigvalsh(A)
    out = {"eig_min": float(w[0]), "eig_max": float(w[-1]),
           "cond": float(w[-1] / w[0]) if w[0] > 0 else float("inf")}
    try:
        cholesky_lower(A)
        out["first_bad_row"] = None
    except NotPositiveDefinite as e:
        out["first_bad_row"], out["g"] = e.index, float(e.g)
    return out
