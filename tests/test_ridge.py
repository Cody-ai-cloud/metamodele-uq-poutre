"""Controles de M0 (src/ridge.py) -- lot L7.

Lancer :  pytest tests/test_ridge.py -v

Principe (consigne L5) : un oracle ne partage aucune ligne de code avec ce qu'il
verifie. Les references sont donc soit scikit-learn ou numpy, soit un calcul
fait a la main et ecrit en dur.

Deux jeux de donnees :
- un jeu synthetique de 53 points (graine litterale 5) : 53 n'est pas multiple
  de 5, donc les plis de validation croisee ont des tailles inegales
  (11, 11, 11, 10, 10), cas ou une moyenne des moyennes de plis serait fausse ;
- le vrai jeu d'apprentissage N = 50, graine 0, lu dans data/doe.npz (lot L6).
"""
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.preprocessing import PolynomialFeatures

import ridge as R

RACINE = Path(__file__).resolve().parent.parent

rng = np.random.default_rng(5)
U = rng.uniform(-1, 1, (53, 4))                                            # (53, 4)
y = np.sin(2 * U[:, 0]) + U[:, 1] ** 2 + 0.1 * rng.normal(size=53)        # (53,)


def vrai_jeu_N50():
    d = np.load(RACINE / "data" / "doe.npz")
    return d["train_N50_g0_U"], d["train_N50_g0_y"]                       # (50, 4), (50,)


# --- poly_features -----------------------------------------------------------

def test_poly_35_and_order():
    """35 colonnes, dans le meme ordre que PolynomialFeatures (constante en premier)."""
    X = R.poly_features(U)
    assert X.shape == (53, 35)
    assert np.allclose(X, PolynomialFeatures(3).fit_transform(U), atol=1e-14, rtol=0)


# --- ridge_fit ---------------------------------------------------------------

def test_hand_example():
    """Calcul fait a la main (cours L7, §11, exercice 2) :
    X = [[1,0],[1,1],[1,2]], y = (1,2,2), lambda = 1
    X^T X + I = [[4,3],[3,6]], X^T y = (5,6), det = 15
    theta = (1/15) (6*5 - 3*6, -3*5 + 4*6) = (12/15, 9/15) = (0,8 ; 0,6)."""
    X = np.array([[1, 0], [1, 1], [1, 2.0]])
    yy = np.array([1, 2, 2.0])
    assert np.allclose(R.ridge_fit(X, yy, 1.0), [0.8, 0.6], atol=1e-12, rtol=0)


def test_against_sklearn_no_intercept():
    """Meme minimiseur que Ridge(fit_intercept=False) : la spec penalise les 35 coefficients."""
    X = R.poly_features(U)
    for lam in [1e-6, 1e-2, 1.0, 50.0]:
        ref = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
        assert np.allclose(R.ridge_fit(X, y, lam), ref, rtol=1e-8, atol=1e-10)


def test_lambda_limits():
    """lambda -> 0 : moindres carres ordinaires ; lambda -> infini : theta -> 0."""
    X = R.poly_features(U)
    mco = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(R.ridge_fit(X, y, 0.0), mco, rtol=1e-6, atol=1e-8)
    assert np.linalg.norm(R.ridge_fit(X, y, 1e12)) < 1e-9


def test_shrinkage_monotone():
    """La norme de theta decroit quand lambda croit (retrecissement)."""
    X = R.poly_features(U)
    normes = [np.linalg.norm(R.ridge_fit(X, y, lam)) for lam in [1e-4, 1e-2, 1, 100]]
    assert all(a > b for a, b in zip(normes, normes[1:]))


# --- kfold et cv_curve -------------------------------------------------------

def test_folds_partition():
    """Les 5 plis de validation couvrent chaque point exactement une fois,
    et aucun point de validation n'est dans l'entrainement de son pli."""
    plis = R.kfold(53, 5, 0)
    validation = np.concatenate([va for _, va in plis])
    assert sorted(validation) == list(range(53))
    for tr, va in plis:
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == 53


def test_cv_against_sklearn():
    """MSE hors-pli = moyenne sur les 53 points, PAS moyenne des 5 moyennes de plis
    (les plis ont des tailles inegales : 11 11 11 10 10)."""
    X = R.poly_features(U)
    plis = R.kfold(53, 5, 0)
    tailles = np.array([len(va) for _, va in plis])
    for lam in [1e-3, 0.1, 10.0]:
        mse_par_pli = -cross_val_score(Ridge(alpha=lam, fit_intercept=False), X, y,
                                       cv=plis, scoring="neg_mean_squared_error")
        ref = np.sum(mse_par_pli * tailles) / 53
        assert np.isclose(R.cv_curve(X, y, [lam], plis)[0], ref, rtol=1e-10)


# --- RidgeM0 : sigma chapeau et intervalle ------------------------------------

def test_sigma_is_out_of_fold():
    """sigma chapeau (un ecart-type, en Hz) est calcule sur les residus HORS-PLI."""
    m = R.RidgeM0(np.logspace(-6, 1, 8), 5, 0).fit(U, y)
    X = R.poly_features(U)
    hors_pli = cross_val_predict(Ridge(alpha=m.lam_, fit_intercept=False), X, y,
                                 cv=R.kfold(53, 5, 0))
    assert np.isclose(m.sigma_, np.sqrt(np.mean((y - hors_pli) ** 2)), rtol=1e-10)


def test_interval_is_constant():
    """La demi-largeur de M0 ne depend pas du point (meme hors du domaine)."""
    m = R.RidgeM0(np.logspace(-6, 1, 8), 5, 0).fit(U, y)
    _, h = m.predict(rng.uniform(-2, 2, (20, 4)))
    assert np.all(h == h[0])


# --- identites du cours ---------------------------------------------------------

def test_primal_equals_dual():
    """(R10) : phi^T (X^T X + lam I)^-1 X^T y = phi^T X^T (X X^T + lam I)^-1 y."""
    X = R.poly_features(U)
    lam = 0.3
    P = R.poly_features(rng.uniform(-1, 1, (7, 4)))
    primal = P @ R.ridge_fit(X, y, lam)
    dual = P @ X.T @ np.linalg.solve(X @ X.T + lam * np.eye(53), y)
    assert np.allclose(primal, dual, rtol=1e-9, atol=1e-11)


def test_dof_is_trace_of_hat():
    """nu(lambda) = somme des s_k^2 / (s_k^2 + lambda) = trace de la matrice chapeau."""
    X = R.poly_features(U)
    lam = 0.7
    H = X @ np.linalg.solve(X.T @ X + lam * np.eye(35), X.T)
    assert np.isclose(R.effective_dof(X, lam), np.trace(H), rtol=1e-10)


# --- sur le vrai jeu N = 50 (data/doe.npz) ----------------------------------

def test_vrai_jeu_N50_rang_plein():
    """Avec N = 50 >= 35 points LHS, X est de rang 35 : la solution a lambda = 0 existe."""
    Ur, _ = vrai_jeu_N50()
    assert np.linalg.matrix_rank(R.poly_features(Ur)) == 35


def test_vrai_jeu_N50_residu_entrainement_optimiste():
    """Cours L7-2, etape 9 : sur 50 points, le residu d'entrainement est plus petit
    que le residu hors-pli (le modele a vu les points)."""
    Ur, yr = vrai_jeu_N50()
    m = R.RidgeM0().fit(Ur, yr)
    rmse_entrainement = np.sqrt(np.mean((yr - m.X_ @ m.theta_) ** 2))
    assert rmse_entrainement < m.sigma_
    assert m.lams[0] < m.lam_ < m.lams[-1]        # lambda retenu pas au bord de la grille
