"""M0 -- Ridge sur base polynomiale de degre 3 en dimension 4 (forme close), lambda par validation croisee a 5 plis.
Shapes : U (N,4) ; X (N,p) avec p=35 ; y (N,) ; theta (p,)."""
from itertools import combinations_with_replacement
import numpy as np

def poly_features(U, degree=3):
    """Monomes de degre <= degree. Colonne 0 = constante. Meme ordre que sklearn PolynomialFeatures."""
    U = np.atleast_2d(U)
    N, D = U.shape
    cols = [np.ones(N)]
    for deg in range(1, degree + 1):
        for idx in combinations_with_replacement(range(D), deg):
            cols.append(np.prod(U[:, idx], axis=1))
    return np.column_stack(cols)                      # (N, C(D+degree, degree))

def ridge_fit(X, y, lam):
    """theta = (X^T X + lam I)^-1 X^T y, par resolution de systeme (jamais d'inverse explicite - coût de calcul élevé)."""
    p = X.shape[1]
    assert X.shape[0] == y.shape[0] and y.ndim == 1
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)       # (p,)

def kfold(N, F=5, seed=0):
    perm = np.random.default_rng(seed).permutation(N)
    return [(np.setdiff1d(perm, f), f) for f in np.array_split(perm, F)]   # (train, validation)

def cv_curve(X, y, lams, folds):
    """MSE hors-pli pour chaque lambda. Retourne (len(lams),)."""
    mse = np.zeros(len(lams))
    for i, lam in enumerate(lams):
        sse = 0.0
        for tr, va in folds:
            th = ridge_fit(X[tr], y[tr], lam)
            sse += np.sum((y[va] - X[va] @ th) ** 2)
        mse[i] = sse / len(y)
    return mse

def oof_residuals(X, y, lam, folds):
    r = np.empty(len(y))
    for tr, va in folds:
        r[va] = y[va] - X[va] @ ridge_fit(X[tr], y[tr], lam)
    return r

def effective_dof(X, lam):
    s = np.linalg.svd(X, compute_uv=False)
    return float(np.sum(s**2 / (s**2 + lam)))          # = tr(H_lambda)

class RidgeM0:
    def __init__(self, lams=np.logspace(-10, 2, 49), F=5, seed=0, degree=3):
        self.lams, self.F, self.seed, self.degree = lams, F, seed, degree

    def fit(self, U, y):
        X = poly_features(U, self.degree)
        folds = kfold(len(y), self.F, self.seed)
        self.cv_ = cv_curve(X, y, self.lams, folds)
        self.lam_ = float(self.lams[int(np.argmin(self.cv_))])
        self.theta_ = ridge_fit(X, y, self.lam_)
        r = oof_residuals(X, y, self.lam_, folds)
        self.sigma_ = float(np.sqrt(np.mean(r**2)))     # écart type HORS-PLI : constante, donc homoscedastique
        self.G_inv_ = np.linalg.inv(X.T @ X + self.lam_ * np.eye(X.shape[1]))   # usage diagnostic seulement
        self.X_ = X
        return self

    def predict(self, U, z=1.959964):
        P = poly_features(U, self.degree)
        mu = P @ self.theta_
        return mu, np.full(len(mu), z * self.sigma_)     # demi-largeur CONSTANTE

    def predict_bayes(self, U, z=1.959964):
        """Hors M0 livre : variance predictive de R&W eq.(2.9) avec lam = sigma_n^2/sigma_p^2."""
        P = poly_features(U, self.degree)
        mu = P @ self.theta_
        var = self.sigma_**2 * (1.0 + np.einsum('ij,jk,ik->i', P, self.G_inv_, P))
        return mu, z * np.sqrt(var)