"""src/sk_reference.py (lot L11) : le meme modele ecrit avec scikit-learn, pour la porte du 8 decembre.

Le jitter du depot vaut eps = 1e-6 tr(K)/N = 1e-6 sigma_f^2 (spec section 4). Il est donc proportionnel a
sigma_f^2 : on l'ecrit comme un bruit blanc FIXE place a l'interieur du produit par la constante,
    k = sigma_f^2 * (Matern_5/2(ell) + 1e-6 * delta) + sigma_n^2 * delta,
ce qui redonne exactement K_sigma = K + (sigma_n^2 + eps) I. alpha=0 : scikit-learn n'ajoute rien d'autre.
scikit-learn optimise theta = log(sigma_f^2, ell_1..4, sigma_n^2) : theta = (2 eta_1, eta_2..eta_5, 2 eta_6).
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import gp as G


def sk_kernel(psi):
    """Noyau scikit-learn equivalent, initialise a psi (6,), avec les memes bornes que gp.BOUNDS."""
    lo, hi = G.PSI_MIN, G.PSI_MAX
    return (ConstantKernel(psi[0] ** 2, (lo[0] ** 2, hi[0] ** 2))
            * (Matern(length_scale=psi[1:5], length_scale_bounds=(lo[1], hi[1]), nu=2.5)
               + WhiteKernel(G.JITTER_REL, noise_level_bounds="fixed"))
            + WhiteKernel(psi[5] ** 2, (lo[5] ** 2, hi[5] ** 2)))


def theta_from_eta(eta):
    return np.r_[2 * eta[0], eta[1:5], 2 * eta[5]]


def eta_from_theta(theta):
    return np.r_[theta[0] / 2, theta[1:5], theta[5] / 2]


def sk_regressor(psi0, n_restarts=4, seed=0, optimizer="fmin_l_bfgs_b"):
    """normalize_y=True : meme centrage-reduction que GP.fit (ecart-type ddof = 0)."""
    return GaussianProcessRegressor(sk_kernel(psi0), alpha=0.0, normalize_y=True, optimizer=optimizer,
                                    n_restarts_optimizer=n_restarts, random_state=seed)


def latent_predict(sk, Xs, y_std):
    """Moyenne et variance LATENTES (sans bruit), dans les unites de y, comme GP.predict du depot.
    scikit-learn ajoute a k(x*, x*) les deux bruits blancs (jitter fixe et sigma_n^2) : on les retire."""
    mu, sd = sk.predict(Xs, return_std=True)
    th = np.exp(sk.kernel_.theta)                       # (sigma_f^2, ell_1..4, sigma_n^2)
    return mu, sd ** 2 - y_std ** 2 * (G.JITTER_REL * th[0] + th[5])


def tight_optimizer(obj_func, initial_theta, bounds):
    """Optimiseur passe a scikit-learn : le meme L-BFGS-B, avec les tolerances resserrees de gp.OPTIONS."""
    from scipy.optimize import minimize
    r = minimize(obj_func, initial_theta, jac=True, method="L-BFGS-B", bounds=bounds, options=G.OPTIONS)
    return r.x, r.fun
