"""tests/test_gp_kernel.py (lot L8) : noyau, K, forme des tableaux, accord avec scikit-learn a 1e-10."""
import numpy as np
import gp as G
from kernels import k_matern52          # noyau du lot L3 (identite ||a||^2+||b||^2-2a.b)

ELL = np.array([1.5, 1.0, 3.0, 0.8])
SF, SN = 1.2, 0.05


def jeu(n, seed):
    rng = np.random.default_rng(seed)                 # graine : entier litteral
    X = rng.uniform(-1.0, 1.0, (n, 4))
    y = 10.0 + 3.0 * X[:, 0] + 2.0 * np.sin(2.0 * X[:, 1]) + X[:, 0] * X[:, 3]
    return X, y


def test_noyau_en_zero_vaut_sigma_f_carre():
    A = jeu(5, 1)[0]
    assert np.allclose(np.diag(G.matern52_ard(A, A, ELL, SF)), SF ** 2, rtol=0, atol=1e-15)


def test_K_symetrique_semi_definie_positive():
    A = jeu(30, 2)[0]
    K = G.matern52_ard(A, A, ELL, SF)
    assert np.allclose(K, K.T, rtol=0, atol=1e-14)
    assert np.linalg.eigvalsh(K).min() > -1e-12


def test_ard_egale_isotrope_sur_coordonnees_mises_a_l_echelle():
    A, B = jeu(30, 3)[0], jeu(20, 4)[0]
    k1 = G.matern52_ard(A, B, ELL, SF)
    k2 = G.matern52_ard(A / ELL, B / ELL, np.ones(4), SF)
    assert np.max(np.abs(k1 - k2)) < 1e-14


def test_formes_de_bout_en_bout():
    X, y = jeu(50, 5)
    Xs = jeu(7, 6)[0]
    g = G.GP(ELL, SF, SN).fit(X, y)
    assert g.Ksig.shape == (50, 50) and g.alpha.shape == (50,)
    assert G.matern52_ard(X, Xs, ELL, SF).shape == (50, 7)
    mu, var = g.predict(Xs)
    assert mu.shape == (7,) and var.shape == (7,) and (var >= 0).all()


def test_accord_avec_scikit_learn_a_1e_10():
    from sklearn.gaussian_process import GaussianProcessRegressor as GPR
    from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern
    X, y = jeu(50, 7)
    Xs = jeu(200, 8)[0]
    g = G.GP(ELL, SF, SN).fit(X, y)
    mu, var = g.predict(Xs)
    kern = C(SF ** 2, "fixed") * Matern(length_scale=ELL, length_scale_bounds="fixed", nu=2.5)
    sk = GPR(kern, alpha=SN ** 2 + g.eps, optimizer=None, normalize_y=True).fit(X, y)
    m2, s2 = sk.predict(Xs, return_std=True)
    assert np.max(np.abs(mu - m2)) < 1e-10
    assert np.max(np.abs(var - s2 ** 2)) < 1e-10


def test_residu_d_apprentissage_egale_bruit_fois_alpha():
    X, y = jeu(50, 9)
    g = G.GP(ELL, SF, SN).fit(X, y)
    K = G.matern52_ard(X, X, ELL, SF)
    assert np.max(np.abs((g.yc - K @ g.alpha) - (SN ** 2 + g.eps) * g.alpha)) < 1e-12


def test_accord_avec_kernels_py_du_depot():
    A, B = jeu(30, 7)[0], jeu(20, 8)[0]
    k_gp = G.matern52_ard(A, B, ELL, SF)
    k_l3 = k_matern52(A, B, sigma_f=SF, ell=ELL)
    assert np.max(np.abs(k_gp - k_l3)) < 1e-12
