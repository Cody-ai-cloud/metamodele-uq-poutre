"""tests/test_calibration.py (lot L16) -- les metriques sur des cas dont on connait la reponse.

Oracles : scipy.stats.norm (logpdf, cdf) ; des donnees gaussiennes synthetiques parfaitement calibrees,
dont la couverture doit retomber sur le niveau nominal a l'erreur d'echantillonnage pres ; des cas a la main.
"""
import numpy as np
import pytest
from scipy.stats import norm

import calibration as C


@pytest.fixture(scope="module")
def calibre():
    """n = 20 000 points : y ~ N(mu, sigma^2) exactement, sigma heteroscedastique."""
    rng = np.random.default_rng(0)
    n = 20_000
    mu = rng.uniform(5, 20, n); sigma = rng.uniform(0.1, 2.0, n)
    return mu + sigma * rng.standard_normal(n), mu, sigma


def test_z95():
    assert C.Z95 == pytest.approx(1.959964, abs=1e-6)


def test_nll_contre_scipy():
    rng = np.random.default_rng(1)
    y, mu, sigma = rng.normal(size=50), rng.normal(size=50), rng.uniform(0.2, 3, 50)
    assert C.nll(y, mu, sigma) == pytest.approx(-np.mean(norm.logpdf(y, mu, sigma)), rel=1e-13)


def test_couverture_d_un_modele_calibre(calibre):
    y, mu, sigma = calibre
    bruit = 4 * np.sqrt(0.95 * 0.05 / len(y))            # 4 ecarts-types binomiaux : 0,0062
    assert abs(C.couverture(y, mu, sigma) - 0.95) < bruit


def test_diagramme_sur_la_diagonale(calibre):
    p, obs = C.diagramme_fiabilite(*calibre)
    assert p.shape == obs.shape == (19,)
    assert np.max(np.abs(obs - p)) < 4 * np.sqrt(0.25 / len(calibre[0]))   # 0,014
    assert C.erreur_calibration(*calibre) < 0.01


def test_surconfiant_sous_la_diagonale(calibre):
    y, mu, sigma = calibre
    p, obs = C.diagramme_fiabilite(y, mu, sigma / 2)       # intervalles deux fois trop etroits
    assert np.all(obs < p)
    attendu = 2 * norm.cdf(0.5 * C.Z95) - 1                # 0,6680 : couverture vraie de mu +- z sigma/2
    assert C.couverture(y, mu, sigma / 2) == pytest.approx(attendu, abs=0.015)


def test_couverture_borne_incluse_et_cas_main():
    y = np.array([0.0, 1.0, 2.0, 10.0]); mu = np.zeros(4); sigma = np.full(4, 1.0)
    assert C.couverture(y, mu, sigma, z=2.0) == 0.75          # 0, 1 et 2 dedans (2 sur la borne), 10 dehors


def test_largeur_mediane():
    assert C.largeur_mediane(np.array([1.0, 2.0, 3.0]), z=2.0) == 8.0   # mediane de 4, 8, 12


def test_rmse():
    assert C.rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt(2.0))


def test_sigma_nul_refuse():
    with pytest.raises(AssertionError):
        C.couverture(np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 1.0]))


def test_demi_largeur_binomiale():
    assert C.demi_largeur_binomiale(0.95, 200) == pytest.approx(0.0302, abs=1e-4)


def test_metriques_cles():
    rng = np.random.default_rng(2)
    m = C.metriques(rng.normal(size=10), np.zeros(10), np.ones(10))
    assert set(m) == {"rmse", "nll", "couverture", "largeur_mediane", "erreur_calibration"}
