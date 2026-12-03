"""Controles du lot L9 (src/cholesky.py et la partie Cholesky de src/gp.py).

Lancer :  pytest tests/test_cholesky.py -v

Principe (consigne L5) : un oracle ne partage aucune ligne de code avec ce qu'il verifie.
References : scipy, numpy, scikit-learn, ou un calcul fait a la main ecrit en dur.
Donnees : le vrai jeu d'apprentissage N = 50, graine 0 (data/doe.npz, lot L6) ;
si le fichier manque, les tests qui en ont besoin sont sautes, pas echoues.
"""
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.stats import multivariate_normal

import cholesky as C
import gp as G

RACINE = Path(__file__).resolve().parent.parent
ELL, SF, SN = np.array([1.5, 1.0, 3.0, 0.8]), 1.2, 0.05


@pytest.fixture(scope="module")
def vrai_jeu():
    f = RACINE / "data" / "doe.npz"
    if not f.exists():
        pytest.skip("data/doe.npz absent (genere au lot L6)")
    d = np.load(f)
    U, y = d["train_N50_g0_U"], d["train_N50_g0_y"]                       # (50, 4), (50,) en Hz
    Us = d["test_S0_U"]                                                   # points de test du domaine
    return U, y, (y - y.mean()) / y.std(), Us


# --- exemple de la page, dimension 3, calcule a la main ------------------------
def test_exemple_a_la_main_dimension_3():
    u = np.array([[-0.6], [0.2], [0.9]])
    y = np.array([0.8, -0.3, 0.5])
    Ks = G.matern52_ard(u, u, np.ones(1), 1.0) + 0.01 * np.eye(3)          # sans jitter, comme sur la page
    L = C.cholesky_lower(Ks)
    main = np.array([[1.0050, 0, 0], [0.6413, 0.7738, 0], [0.2818, 0.6800, 0.6843]])
    assert np.max(np.abs(L - main)) < 2e-4
    assert np.max(np.abs(C.chol_solve(L, y) - [2.2472, -3.2075, 2.1097])) < 2e-3
    T1, T2, T3 = G.lml_terms(L, y)
    assert -(T1 + T2 + T3) == pytest.approx(-4.0335, abs=2e-3)


# --- briques contre scipy / numpy ----------------------------------------------
def test_cholesky_a_la_main_contre_scipy(vrai_jeu):
    U = vrai_jeu[0]
    Ks, _ = G.build_K_sigma(U, ELL, SF, SN)
    L = C.cholesky_lower(Ks)
    assert np.max(np.abs(L - sla.cholesky(Ks, lower=True))) < 1e-12
    assert np.max(np.abs(L @ L.T - Ks)) < 1e-12
    assert np.all(np.triu(L, 1) == 0) and np.all(np.diag(L) > 0)


def test_scipy_renvoie_la_superieure_par_defaut():
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    assert sla.cholesky(A)[1, 0] == 0.0                                    # piege du §2 de la page
    assert C.factor(A)[0, 1] == 0.0


def test_substitutions_contre_scipy(vrai_jeu):
    U, _, yc, _ = vrai_jeu
    L = C.factor(G.build_K_sigma(U, ELL, SF, SN)[0])
    assert np.max(np.abs(C.forward_sub(L, yc) - sla.solve_triangular(L, yc, lower=True))) < 1e-10
    assert np.max(np.abs(C.chol_solve(L, yc) - sla.cho_solve((L, True), yc))) < 1e-8


def test_residu_sans_inversion(vrai_jeu):
    U, _, yc, _ = vrai_jeu
    Ks = G.build_K_sigma(U, ELL, SF, SN)[0]
    assert np.max(np.abs(Ks @ C.chol_solve(C.factor(Ks), yc) - yc)) < 1e-10


def test_logdet_contre_slogdet(vrai_jeu):
    U = vrai_jeu[0]
    Ks = G.build_K_sigma(U, ELL, SF, SN)[0]
    assert C.logdet_from_chol(C.factor(Ks)) == pytest.approx(np.linalg.slogdet(Ks)[1], abs=1e-10)


def test_logdet_quand_det_sous_deborde():
    A = 0.1 * np.eye(400)                                                  # det = 1e-400 : 0.0 en double
    assert np.linalg.det(A) == 0.0
    assert C.logdet_from_chol(C.factor(A)) == pytest.approx(400 * np.log(0.1), rel=1e-12)


# --- log-vraisemblance ------------------------------------------------------------
def test_vraisemblance_contre_densite_gaussienne(vrai_jeu):
    U, _, yc, _ = vrai_jeu
    Ks = G.build_K_sigma(U, ELL, SF, SN)[0]
    ref = multivariate_normal(mean=np.zeros(len(yc)), cov=Ks).logpdf(yc)
    assert G.log_marginal_likelihood(U, yc, ELL, SF, SN) == pytest.approx(ref, abs=1e-8)


def test_vraisemblance_contre_scikit_learn(vrai_jeu):
    from sklearn.gaussian_process import GaussianProcessRegressor as GPR
    from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern
    U, y, _, _ = vrai_jeu
    g = G.GP(ELL, SF, SN).fit(U, y)
    kern = Ck(SF ** 2, "fixed") * Matern(length_scale=ELL, length_scale_bounds="fixed", nu=2.5)
    sk = GPR(kern, alpha=SN ** 2 + g.eps, optimizer=None, normalize_y=True).fit(U, y)
    assert g.log_marginal_likelihood() == pytest.approx(sk.log_marginal_likelihood_value_, abs=1e-8)
    assert np.max(np.abs(g.L - sk.L_)) < 1e-12


def test_trois_termes(vrai_jeu):
    U, y, yc, _ = vrai_jeu
    g = G.GP(ELL, SF, SN).fit(U, y)
    T1, T2, T3 = g.lml_terms()
    assert -(T1 + T2 + T3) == pytest.approx(G.log_marginal_likelihood(U, yc, ELL, SF, SN), abs=1e-12)
    assert T1 > 0 and T3 == pytest.approx(25 * np.log(2 * np.pi))
    assert T1 == pytest.approx(0.5 * yc @ np.linalg.solve(g.Ksig, yc), rel=1e-10)


def test_variance_par_v_egale_formule_directe(vrai_jeu):
    U, y, _, Us = vrai_jeu
    g = G.GP(ELL, SF, SN).fit(U, y)
    Kx = G.matern52_ard(U, Us, ELL, SF)
    var_ref = SF ** 2 - np.sum(Kx * np.linalg.solve(g.Ksig, Kx), axis=0)
    assert np.max(np.abs(g.predict(Us)[1] - g.sy ** 2 * np.maximum(var_ref, 0))) < 1e-10


# --- echecs et jitter ------------------------------------------------------------------
def test_echec_localise_a_la_bonne_ligne():
    with pytest.raises(C.NotPositiveDefinite) as e:
        C.cholesky_lower(np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]]))
    assert e.value.index == 1 and e.value.g == 0.0                         # g_2 = 0 exactement
    with pytest.raises(C.NotPositiveDefinite) as e:
        C.factor(np.array([[1., 2.], [2., 1.]]))
    assert e.value.index == 1 and e.value.g == pytest.approx(-3.0)


def test_point_duplique_echoue_sans_jitter_passe_avec(vrai_jeu):
    U = vrai_jeu[0]
    Ud = np.vstack([U, U[:1]])                                             # (51, 4) : le point 1 en double
    K = G.matern52_ard(Ud, Ud, np.ones(4), 1.0)
    with pytest.raises(C.NotPositiveDefinite):
        C.cholesky_lower(K)
    Ks, eps = G.build_K_sigma(Ud, np.ones(4), 1.0, 0.0)
    L = C.factor(Ks)
    assert np.min(np.diag(L) ** 2) >= eps * (1 - 1e-6)                    # plancher (6.4) : g_i >= delta


def test_plafond_du_conditionnement(vrai_jeu):
    U = vrai_jeu[0]
    N = len(U)
    for sn in (0.1, 1e-3, 0.0):
        Ks, eps = G.build_K_sigma(U, np.full(4, 5.0), 1.0, sn)
        w = np.linalg.eigvalsh(Ks)
        assert w[-1] / w[0] <= (1 + N / (sn ** 2 + eps)) * (1 + 1e-9)      # borne (6.3)


def test_diagnose():
    d = C.diagnose(np.array([[1., 2.], [2., 1.]]))
    assert d["first_bad_row"] == 1 and d["eig_min"] == pytest.approx(-1.0) and d["cond"] == float("inf")
