"""tests/test_ensemble.py (lot L15) -- agregation des NM membres et decomposition de la variance.

Oracles, aucun ne partage de ligne avec src/ensemble.py :
  1. l'ecriture de Lakshminarayanan et al. (2017, section 2.4), sigma_*^2 = (1/NM) sum (sigma_m^2 + mu_m^2) - mu_*^2,
     calculee ici en boucles Python, hors de NumPy ;
  2. un tirage Monte Carlo du melange (un membre au hasard, puis une valeur dans sa gaussienne) ;
  3. des cas calcules a la main (NM = 2) ;
  4. predire_hz du lot L14 pour le retour en Hz (un ensemble a un seul membre).
La demonstration de la formule n'est PAS testee ici : elle est a produire seul (objet n. 3).
"""
import math

import numpy as np
import pytest

import ensemble as E


def _tirage(NM, n, graine):
    rng = np.random.default_rng(graine)
    return rng.normal(3.0, 2.0, (NM, n)), rng.uniform(0.05, 1.5, (NM, n))


def test_contre_l_ecriture_de_l_article():
    MU, VAR = _tirage(5, 30, 0)
    mb, va, ve, vt = E.decomposer_variance(MU, VAR)
    for i in range(30):
        mu_star = sum(MU[m, i] for m in range(5)) / 5
        v_star = sum(VAR[m, i] + MU[m, i] ** 2 for m in range(5)) / 5 - mu_star ** 2
        assert mb[i] == pytest.approx(mu_star, rel=1e-13)
        assert vt[i] == pytest.approx(v_star, rel=1e-10)


def test_contre_monte_carlo():
    """400 000 tirages du melange : la variance empirique retombe sur var_tot a l'erreur d'echantillonnage pres."""
    MU, VAR = _tirage(5, 4, 1)
    _, _, _, vt = E.decomposer_variance(MU, VAR)
    rng = np.random.default_rng(7)
    for i in range(4):
        m = rng.integers(0, 5, size=400_000)
        ech = rng.normal(MU[m, i], np.sqrt(VAR[m, i]))
        assert ech.var() == pytest.approx(vt[i], rel=0.02)


def test_cas_a_la_main_division_par_NM():
    """NM = 2, mu = (0, 2), sigma^2 = (1, 1) : mu_bar = 1, aleatoire = 1, epistemique = 1 (et non 2 : ddof = 0)."""
    mb, va, ve, vt = E.decomposer_variance(np.array([[0.0], [2.0]]), np.array([[1.0], [1.0]]))
    assert (mb[0], va[0], ve[0], vt[0]) == (1.0, 1.0, 1.0, 2.0)


def test_membres_identiques_rien_d_epistemique():
    MU = np.tile(np.array([1.0, -2.0, 5.0]), (5, 1))
    VAR = np.tile(np.array([0.1, 0.2, 0.3]), (5, 1))
    mb, va, ve, vt = E.decomposer_variance(MU, VAR)
    assert np.array_equal(ve, np.zeros(3)) and np.allclose(va, [0.1, 0.2, 0.3], rtol=1e-15)


def test_parts_positives_et_somme():
    MU, VAR = _tirage(5, 50, 2)
    mb, va, ve, vt = E.decomposer_variance(MU, VAR)
    assert np.all(va > 0) and np.all(ve >= 0) and np.array_equal(vt, va + ve)


def test_formes_refusees():
    MU, VAR = _tirage(5, 10, 3)
    with pytest.raises(AssertionError):
        E.decomposer_variance(MU, VAR.T)
    with pytest.raises(AssertionError):
        E.decomposer_variance(MU, np.log(VAR))          # log sigma^2 passe par erreur : valeurs negatives


def test_axe_des_membres_et_pas_des_points():
    """NM = 5, n = 3 : une moyenne sur le mauvais axe rendrait 5 valeurs, pas 3."""
    MU, VAR = _tirage(5, 3, 4)
    mb, _, _, _ = E.decomposer_variance(MU, VAR)
    assert mb.shape == (3,) and mb[0] == pytest.approx(MU[:, 0].sum() / 5, rel=1e-14)


def test_retour_en_hz_un_seul_membre_egal_predire_hz():
    m = E.creer_membre(0)
    U = np.random.default_rng(5).uniform(-1, 1, (20, 4))
    p = E.predire_ensemble_hz([m], U, y_bar=9.3, sigma_y=5.7)
    mu, sg = E.predire_hz(m, U, 9.3, 5.7)
    assert np.allclose(p["mu"], mu, rtol=1e-13) and np.allclose(p["var_tot"], sg ** 2, rtol=1e-12)
    assert np.array_equal(p["var_epi"], np.zeros(20))


def test_retour_en_hz_variance_au_carre():
    membres = [E.creer_membre(g) for g in range(3)]
    U = np.random.default_rng(6).uniform(-1, 1, (8, 4))
    a = E.predire_ensemble_hz(membres, U, y_bar=0.0, sigma_y=1.0)
    b = E.predire_ensemble_hz(membres, U, y_bar=4.0, sigma_y=3.0)
    assert np.allclose(b["mu"], 4.0 + 3.0 * a["mu"], rtol=1e-13)
    for k in ("var_alea", "var_epi", "var_tot"):
        assert np.allclose(b[k], 9.0 * a[k], rtol=1e-12)


def test_predire_ensemble_formes():
    membres = [E.creer_membre(g) for g in range(5)]
    MU, LOGVAR = E.predire_ensemble(membres, np.zeros((7, 4)))
    assert MU.shape == LOGVAR.shape == (5, 7)


def test_graines_differentes_membres_differents_et_reproductibles():
    rng = np.random.default_rng(8)
    U = rng.uniform(-1, 1, (40, 4)); y = 10 + U @ np.array([3.0, 1.0, 0.2, -1.0])
    a, _, yb, sy = E.entrainer_ensemble(U, y, NM_=3, n_epoques=3, patience=10 ** 9)
    b, _, _, _ = E.entrainer_ensemble(U, y, NM_=3, n_epoques=3, patience=10 ** 9)
    Ut = rng.uniform(-1, 1, (5, 4))
    MA, _ = E.predire_ensemble(a, Ut); MB, _ = E.predire_ensemble(b, Ut)
    assert np.array_equal(MA, MB)                          # meme graines -> memes membres, bit a bit
    assert not np.allclose(MA[0], MA[1])                   # graines 0 et 1 -> membres differents
