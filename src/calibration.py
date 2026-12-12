"""src/calibration.py (lot L16) -- mesurer une honnetete, pas seulement une precision.

Toutes les fonctions prennent, pour n points de test :
    y     (n,)  valeur vraie f_1 en Hz
    mu    (n,)  moyenne predite en Hz
    sigma (n,)  ecart-type predit en Hz, strictement positif
et rendent des scalaires sans dimension, sauf rmse et largeur_mediane (en Hz).

Les quatre metriques de la spec (section 6), plus le diagramme de fiabilite :
    rmse                 -- situe la precision ;
    nll                  -- l'incertitude est-elle informative ? (constante 1/2 log 2 pi REMISE ici) ;
    couverture           -- l'incertitude est-elle honnete ? c_0,95 = (1/n) sum 1[|y - mu| <= z sigma] ;
    largeur_mediane      -- un modele peut acheter sa couverture en devenant inutile ;
    diagramme_fiabilite  -- couverture observee contre couverture nominale, sur une grille de niveaux.
Intervalle central gaussien de niveau p : mu +- z_p sigma, avec z_p = Phi^-1((1 + p) / 2).
Pour M2, c'est l'approximation gaussienne du melange (Lakshminarayanan et al. 2017, section 2.4).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

Z95 = float(norm.ppf(0.975))          # 1,959964 : le z du lot L7, recalcule et non recopie
NIVEAUX = np.round(np.arange(0.05, 1.0, 0.05), 2)   # 0,05 ... 0,95 : 19 niveaux


def _verifier(y, mu, sigma):
    y, mu, sigma = (np.asarray(a, dtype=float) for a in (y, mu, sigma))
    assert y.ndim == 1 and y.shape == mu.shape == sigma.shape, (y.shape, mu.shape, sigma.shape)
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0), "sigma doit etre fini et strictement positif"
    return y, mu, sigma


def z_niveau(p) -> np.ndarray:
    """Quantile tel que l'intervalle central mu +- z sigma contienne la proportion p d'une gaussienne."""
    p = np.asarray(p, dtype=float)
    assert np.all((p > 0) & (p < 1))
    return norm.ppf(0.5 * (1.0 + p))


def rmse(y, mu) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(np.sqrt(np.mean((y - mu) ** 2)))


def nll(y, mu, sigma) -> float:
    """NLL moyenne gaussienne, constante comprise : (1/n) sum [1/2 log(2 pi sigma^2) + (y - mu)^2 / (2 sigma^2)].
    Unite : sans dimension en apparence, mais elle depend de l'unite de y (ici le Hz) par le log sigma."""
    y, mu, sigma = _verifier(y, mu, sigma)
    return float(np.mean(0.5 * np.log(2.0 * np.pi * sigma ** 2) + 0.5 * ((y - mu) / sigma) ** 2))


def couverture(y, mu, sigma, z: float = Z95) -> float:
    """Proportion des points dont la valeur vraie tombe dans mu +- z sigma (bornes incluses)."""
    y, mu, sigma = _verifier(y, mu, sigma)
    return float(np.mean(np.abs(y - mu) <= z * sigma))


def largeur_mediane(sigma, z: float = Z95) -> float:
    """Mediane de la largeur totale 2 z sigma de l'intervalle, en Hz."""
    return float(np.median(2.0 * z * np.asarray(sigma, float)))


def diagramme_fiabilite(y, mu, sigma, niveaux=NIVEAUX):
    """(niveaux nominaux (K,), couvertures observees (K,)). Diagonale = calibration parfaite ;
    courbe SOUS la diagonale = modele surconfiant (intervalles trop etroits)."""
    y, mu, sigma = _verifier(y, mu, sigma)
    e = np.abs(y - mu) / sigma                                   # (n,) erreur reduite
    zs = z_niveau(niveaux)                                       # (K,)
    obs = np.mean(e[None, :] <= zs[:, None], axis=1)             # (K,)
    return np.asarray(niveaux, float), obs


def erreur_calibration(y, mu, sigma, niveaux=NIVEAUX) -> float:
    """Ecart moyen absolu a la diagonale du diagramme de fiabilite (un resume en un nombre)."""
    p, obs = diagramme_fiabilite(y, mu, sigma, niveaux)
    return float(np.mean(np.abs(obs - p)))


def metriques(y, mu, sigma) -> dict:
    """Les cinq nombres d'un couple (modele, coquille), dans un dict : rapport et figures lisent ceci."""
    return dict(rmse=rmse(y, mu), nll=nll(y, mu, sigma), couverture=couverture(y, mu, sigma),
                largeur_mediane=largeur_mediane(sigma), erreur_calibration=erreur_calibration(y, mu, sigma))


def demi_largeur_binomiale(p: float, n: int, z: float = Z95) -> float:
    """Demi-largeur de la fluctuation d'echantillonnage d'une couverture mesuree sur n points, si la vraie
    couverture vaut p : z sqrt(p (1 - p) / n). A n = 200 et p = 0,95 : 0,030. Sert a lire la figure 1."""
    return float(z * np.sqrt(p * (1.0 - p) / n))
