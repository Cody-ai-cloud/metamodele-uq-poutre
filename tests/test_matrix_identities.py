"""Controle numerique des deux identites matricielles du lot L2.

    (1)   d/dpsi  log|A(psi)|  =  tr( A^{-1} dA/dpsi )
    (2)   d/dpsi  A^{-1}(psi)  = -A^{-1} (dA/dpsi) A^{-1}

La matrice de test est symetrique definie positive PAR CONSTRUCTION, et non
par tirage au hasard :

    B(psi) = B0 + psi * B1            de taille (p, n)
    A(psi) = B(psi)^T B(psi) + I      de taille (n, n)

B^T B est semi-definie positive pour tout B, donc lambda_min(A) >= 1 pour tout
psi : la matrice est SPD quel que soit le point de derivation, et son
conditionnement reste borne. Un tirage direct de matrice symetrique ne donne
aucune de ces deux garanties.

La derivee analytique de A est exacte, pas approchee :

    dA/dpsi = B1^T B(psi) + B(psi)^T B1

Verification par differences finies centrees, erreur de troncature O(h^2).

Lancer :   pytest -q test_matrix_identities.py
Ou :       python test_matrix_identities.py     (affiche le balayage en h)
"""

import numpy as np

N = 3          # dimension de A
P = 5          # nombre de lignes de B (P >= N n'est pas requis)
SEED = 0
PSI = 0.7      # point de derivation
TOL = 1e-6     # tolerance sur l'erreur relative
H_DEFAULT = 1e-5   # ~ eps_machine^(1/3), voir choose_h()


# --------------------------------------------------------------------------
# Le probleme
# --------------------------------------------------------------------------

def make_problem(n=N, p=P, seed=SEED):
    """Deux matrices fixes B0, B1 de taille (p, n). Graine fixee : reproductible."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((p, n)), rng.standard_normal((p, n))


B0, B1 = make_problem()


def A_of(psi):
    """A(psi) = B(psi)^T B(psi) + I, symetrique definie positive pour tout psi."""
    B = B0 + psi * B1
    return B.T @ B + np.eye(B.shape[1])


def dA_of(psi):
    """dA/dpsi exacte, par la regle du produit : (dB)^T B + B^T (dB), avec dB = B1."""
    B = B0 + psi * B1
    return B1.T @ B + B.T @ B1


# --------------------------------------------------------------------------
# Les deux membres de gauche, calcules comme dans le depot
# --------------------------------------------------------------------------

def logdet_cholesky(A):
    """log|A| = 2 * somme(log L_ii) avec A = L L^T. Jamais via det(A), qui
    deborde ou s'annule des que N est grand."""
    L = np.linalg.cholesky(A)
    return 2.0 * np.sum(np.log(np.diag(L)))


def trace_of_product(M, S):
    """tr(M S) sans former le produit matriciel, pour M et S symetriques :
    tr(M S) = somme_{ij} M_ij S_ij.  Cout O(N^2) au lieu de O(N^3)."""
    return float(np.sum(M * S))


def grad_logdet_analytic(psi):
    A, dA = A_of(psi), dA_of(psi)
    Ainv = np.linalg.inv(A)              # 3x3 : inversion explicite acceptable ici
    return trace_of_product(Ainv, dA)


def grad_inverse_analytic(psi):
    A, dA = A_of(psi), dA_of(psi)
    Ainv = np.linalg.inv(A)
    return -Ainv @ dA @ Ainv


# --------------------------------------------------------------------------
# Differences finies centrees
# --------------------------------------------------------------------------

def central_diff(f, psi, h):
    """(f(psi+h) - f(psi-h)) / (2h). Erreur de troncature O(h^2)."""
    return (f(psi + h) - f(psi - h)) / (2.0 * h)


def choose_h(psi, eps=np.finfo(float).eps):
    """h optimal pour une difference CENTREE : h ~ eps^(1/3), mis a l'echelle de psi.

    Erreur totale = troncature O(h^2) + arrondi O(eps/h).
    Minimum en h ~ eps^(1/3) ~ 6e-6, erreur plancher ~ eps^(2/3) ~ 4e-11.
    Attention : pour une difference AVANT, l'optimum est eps^(1/2) ~ 1e-8.
    Ce n'est pas le meme exposant."""
    return eps ** (1.0 / 3.0) * max(1.0, abs(psi))


def rel_err(a, b):
    """Erreur relative en norme de Frobenius, robuste au cas b = 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / denom) if denom > 0 else float(np.linalg.norm(a - b))


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_A_is_spd():
    """Garde-fou : si A n'est pas SPD, les deux identites ne sont pas en cause."""
    for psi in (-2.0, -0.3, 0.0, PSI, 3.0):
        A = A_of(psi)
        assert np.allclose(A, A.T), "A doit etre symetrique"
        assert np.linalg.eigvalsh(A).min() > 0.999, "lambda_min(A) doit etre >= 1"
        np.linalg.cholesky(A)          # leve LinAlgError si non SPD


def test_dA_matches_finite_difference():
    """La derivee analytique de A elle-meme, avant toute identite."""
    h = choose_h(PSI)
    fd = central_diff(A_of, PSI, h)
    assert rel_err(fd, dA_of(PSI)) < TOL


def test_identity_logdet():
    """d/dpsi log|A| = tr(A^{-1} dA/dpsi)."""
    h = choose_h(PSI)
    fd = central_diff(lambda p: logdet_cholesky(A_of(p)), PSI, h)
    ana = grad_logdet_analytic(PSI)
    assert rel_err(fd, ana) < TOL, f"fd={fd!r} ana={ana!r}"


def test_identity_inverse():
    """d/dpsi A^{-1} = -A^{-1} (dA/dpsi) A^{-1}."""
    h = choose_h(PSI)
    fd = central_diff(lambda p: np.linalg.inv(A_of(p)), PSI, h)
    ana = grad_inverse_analytic(PSI)
    assert rel_err(fd, ana) < TOL


def test_trace_permutation():
    """tr(AB) = tr(BA), et la forme quadratique est la trace d'un produit
    exterieur : alpha^T M alpha = tr(alpha alpha^T M). C'est la permutation
    qui factorise le gradient du lot L10."""
    rng = np.random.default_rng(1)
    M = dA_of(PSI)
    alpha = rng.standard_normal(N)
    quad = float(alpha @ M @ alpha)                      # scalaire, (1,1)
    tr = float(np.trace(np.outer(alpha, alpha) @ M))     # trace d'une (N,N)
    assert abs(quad - tr) < 1e-12 * max(1.0, abs(quad))


def test_h_too_small_degrades():
    """Preuve negative : h = 1e-12 fait perdre au moins trois ordres de
    grandeur de precision par rapport a h = eps^(1/3). Le test echoue si
    jamais quelqu'un remplace choose_h() par une constante trop petite."""
    f = lambda p: logdet_cholesky(A_of(p))
    ana = grad_logdet_analytic(PSI)
    e_good = rel_err(central_diff(f, PSI, choose_h(PSI)), ana)
    e_bad = rel_err(central_diff(f, PSI, 1e-12), ana)
    assert e_bad > 1e3 * max(e_good, 1e-16)


# --------------------------------------------------------------------------
# Balayage en h : la courbe en V troncature / arrondi
# --------------------------------------------------------------------------

def sweep_h():
    f_log = lambda p: logdet_cholesky(A_of(p))
    f_inv = lambda p: np.linalg.inv(A_of(p))
    ana_log, ana_inv = grad_logdet_analytic(PSI), grad_inverse_analytic(PSI)

    print(f"A in R^{{{N}x{N}}}, SPD par construction B^T B + I, "
          f"lambda_min = {np.linalg.eigvalsh(A_of(PSI)).min():.4f}, "
          f"cond = {np.linalg.cond(A_of(PSI)):.2f}")
    print(f"psi = {PSI},  h optimal theorique = {choose_h(PSI):.3e}\n")
    print(f"{'h':>10} | {'err. rel. log|A|':>18} | {'err. rel. A^-1':>16}")
    print("-" * 52)
    rows = []
    for k in range(1, 15):
        h = 10.0 ** (-k)
        e1 = rel_err(central_diff(f_log, PSI, h), ana_log)
        e2 = rel_err(central_diff(f_inv, PSI, h), ana_inv)
        rows.append((h, e1, e2))
        print(f"{h:10.0e} | {e1:18.3e} | {e2:16.3e}")
    best = min(rows, key=lambda r: r[1])
    print(f"\nMeilleur h observe : {best[0]:.0e}  (err. rel. {best[1]:.3e})")
    return rows


if __name__ == "__main__":
    sweep_h()
    print("\nValeurs analytiques au point de derivation :")
    print(f"  d/dpsi log|A| = {grad_logdet_analytic(PSI):.12f}")
    print("  d/dpsi A^-1 =")
    print(grad_inverse_analytic(PSI))
