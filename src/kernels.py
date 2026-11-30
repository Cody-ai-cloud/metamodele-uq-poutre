# src/kernels.py
import numpy as np


def _r2(U, V, ell):
    """Carre de la distance normalisee par les longueurs de correlation (ARD).

    U : (n, d) points. V : (m, d) points. ell : (d,) longueurs de correlation.
    Retourne (n, m). Identite utilisee : ||a-b||^2 = ||a||^2 - 2 a.b + ||b||^2,
    qui evite toute boucle Python et ramene le calcul a un produit matriciel.
    """
    U = np.atleast_2d(np.asarray(U, float))
    V = np.atleast_2d(np.asarray(V, float))
    ell = np.asarray(ell, float).reshape(1, -1)
    Un, Vn = U / ell, V / ell
    d2 = (Un**2).sum(1)[:, None] + (Vn**2).sum(1)[None, :] - 2.0 * Un @ Vn.T
    return np.maximum(d2, 0.0)          # l'identite peut rendre -1e-17


def k_se(U, V, sigma_f=1.0, ell=1.0):
    """Noyau gaussien (squared exponential, RBF) : sigma_f^2 exp(-r^2/2)."""
    return sigma_f**2 * np.exp(-0.5 * _r2(U, V, ell))


def k_matern52(U, V, sigma_f=1.0, ell=1.0):
    """Matern nu=5/2 : sigma_f^2 (1 + s + s^2/3) exp(-s), avec s = sqrt(5) r."""
    s = np.sqrt(5.0) * np.sqrt(_r2(U, V, ell))
    return sigma_f**2 * (1.0 + s + s**2 / 3.0) * np.exp(-s)