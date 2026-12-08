"""tests/test_gradients.py (lot L10) : gradient analytique contre differences finies centrees, composante par composante.

Jeu : train_N50_g0 de data/doe.npz (le vrai jeu du projet), sorties centrees-reduites comme dans GP.fit.
Pas h = 1e-5 sur les logarithmes ; tolerance 1e-6 sur l'erreur relative (justification : page L10, section 7.5).
Les differences finies appellent lml_eta, qui ne partage rien de la partie gradient de lml_and_grad (Xi, dK, traces).
"""
from pathlib import Path

import numpy as np
import pytest

import gp as G

H = 1e-5
TOL = 1e-6
RACINE = Path(__file__).resolve().parent.parent

ETAS = [np.log([1.0, 1.0, 1.0, 1.0, 1.0, 0.1]),
        np.log([1.2, 1.5, 1.0, 3.0, 0.8, 0.05]),       # reglages de L8 et L9
        np.log([1.7, 2.5, 0.7, 1.2, 3.0, 0.05])]


@pytest.fixture(scope="module")
def jeu():
    d = np.load(RACINE / "data" / "doe.npz")
    U, y = d["train_N50_g0_U"], d["train_N50_g0_y"]
    return U, (y - y.mean()) / y.std()          # ddof = 0, comme GP.fit


@pytest.mark.parametrize("a", range(6))
@pytest.mark.parametrize("ie", range(len(ETAS)))
def test_composante(jeu, a, ie):
    X, yc = jeu
    eta = ETAS[ie]
    _, g = G.lml_and_grad(eta, X, yc)
    e = np.zeros(6)
    e[a] = H
    fd = (G.lml_eta(eta + e, X, yc) - G.lml_eta(eta - e, X, yc)) / (2 * H)
    rel = abs(g[a] - fd) / max(abs(g[a]), abs(fd))
    assert rel < TOL, f"composante {a} : analytique {g[a]:.10g}, DF {fd:.10g}, relative {rel:.2e}"


def test_valeur_identique_a_log_marginal_likelihood(jeu):
    X, yc = jeu
    v, _ = G.lml_and_grad(ETAS[1], X, yc)
    assert abs(v - G.lml_eta(ETAS[1], X, yc)) < 1e-12
