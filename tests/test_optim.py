"""tests/test_optim.py (lot L11) : optimisation des hyperparametres et porte du 8 decembre.

Jeu : train_N50_g0 (rapide). La comparaison sur les 12 jeux est dans tools/compare_sklearn.py.
"""
from pathlib import Path

import numpy as np
import pytest

import gp as G
import sk_reference as S

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

RACINE = Path(__file__).resolve().parent.parent
PSI_TEST = np.array([1.2, 1.5, 1.0, 3.0, 0.8, 0.05])                 # reglages de L8 a L10
PSI_PIEGE = np.array([0.968, 2.571, 1.722, 3.32, 14.518, 0.004])     # depart qui tombe sur le plateau (page 4.3)


@pytest.fixture(scope="module")
def jeu():
    d = np.load(RACINE / "data" / "doe.npz")
    U, y = d["train_N50_g0_U"], d["train_N50_g0_y"]
    return U, y, (y - y.mean()) / y.std()


@pytest.fixture(scope="module")
def ajuste(jeu):
    U, _, yc = jeu
    return G.fit_hyperparams(U, yc, n_starts=5, seed=50_000)


def test_meme_fonction_que_sklearn(jeu):
    """Avant de comparer deux optimums, verifier qu'on optimise la meme fonction (jitter compris)."""
    U, y, yc = jeu
    sk = S.sk_regressor(PSI_TEST, optimizer=None).fit(U, y)
    L_sk, g_sk = sk.log_marginal_likelihood(sk.kernel_.theta, eval_gradient=True)
    L, g = G.lml_and_grad(np.log(PSI_TEST), U, yc)
    assert abs(L - L_sk) / abs(L_sk) < 1e-12
    g_sk_eta = np.r_[2 * g_sk[0], g_sk[1:5], 2 * g_sk[5]]            # d/d eta = 2 d/d theta pour sigma_f, sigma_n
    assert np.max(np.abs(g - g_sk_eta) / np.abs(g)) < 1e-10


def test_garder_le_meilleur(ajuste):
    assert ajuste["lml"] == max(run["lml"] for run in ajuste["runs"])


def test_plateau_bruit_blanc(jeu):
    """Une seule montee depuis le depart piege finit sur K_sigma = I : L = -N/2 (1 + log 2 pi)."""
    U, _, yc = jeu
    N = len(yc)
    r = G.climb(np.log(PSI_PIEGE), U, yc)
    assert abs(-r.fun - (-N / 2 * (1 + np.log(2 * np.pi)))) < 1e-6


def test_multistart_echappe_au_plateau(jeu, ajuste):
    N = len(jeu[2])
    assert ajuste["lml"] > -N / 2 * (1 + np.log(2 * np.pi)) + 50


def test_conditions_d_optimalite(jeu, ajuste):
    """Composantes libres : pente quasi nulle. Composantes a une borne : la pente pousse vers l'exterieur."""
    U, _, yc = jeu
    _, g = G.lml_and_grad(ajuste["eta"], U, yc)
    b = ajuste["bounds"]
    assert np.all(np.abs(g[b == 0]) < 1e-3)
    assert np.all(g[b == -1] <= 0) and np.all(g[b == 1] >= 0)


def test_memes_predictions_que_sklearn_aux_psi_appris(jeu, ajuste):
    """Porte du 8 decembre, volet 'meme fonction' : a hyperparametres identiques (ceux appris), moyenne (Hz)
    et variance latente (Hz^2) sur les 800 points de test, a 1e-6 pres en absolu (convention de verif_l9)."""
    U, y, _ = jeu
    d = np.load(RACINE / "data" / "doe.npz")
    Us = np.vstack([d[f"test_S{k}_U"] for k in range(4)])
    p = ajuste["psi"]
    mu, var = G.GP(p[1:5], p[0], p[5]).fit(U, y).predict(Us)
    sk = S.sk_regressor(p, optimizer=None).fit(U, y)
    mu_sk, var_sk = S.latent_predict(sk, Us, y.std())
    assert np.max(np.abs(mu - mu_sk)) < 1e-6
    assert np.max(np.abs(var - var_sk)) < 1e-6


def test_porte_du_8_decembre(jeu, ajuste):
    """Porte du 8 decembre, volet 'meme sommet' : L* a 1e-6 pres en absolu (convention de verif_l9),
    donc aussi en relatif ; psi* a 1e-4 (plancher d'arrondi, page L11 section 8.3)."""
    U, y, yc = jeu
    psi0 = np.sqrt(G.START_MIN * G.START_MAX)
    sk = S.sk_regressor(psi0, n_restarts=4, seed=0, optimizer=S.tight_optimizer).fit(U, y)
    L_sk = sk.log_marginal_likelihood_value_
    assert abs(ajuste["lml"] - L_sk) < 1e-6
    psi_sk = np.exp(S.eta_from_theta(sk.kernel_.theta))
    assert np.max(np.abs(ajuste["psi"] - psi_sk) / ajuste["psi"]) < 1e-4      # plancher d'arrondi : page L11 section 8.3


def test_departs_concordants(ajuste):
    """Les montees arrivees au meilleur doivent donner les memes psi : sinon les tolerances sont trop laches."""
    bons = [r for r in ajuste["runs"] if r["lml"] > ajuste["lml"] - 1e-6]
    assert len(bons) >= 2
    P = np.exp(np.array([r["eta"] for r in bons]))
    assert np.max((P.max(0) - P.min(0)) / P.mean(0)) < 1e-5
