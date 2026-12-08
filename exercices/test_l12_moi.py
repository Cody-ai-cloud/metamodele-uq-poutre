"""exercices/test_l12_moi.py -- compare ta version (l12_moi.py) a celle du depot (src/).

Lancer :  python -m pytest -q exercices
Lire les echecs de haut en bas : chaque test dit ce qui cloche.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l12_moi as MOI
import mlp_numpy as REF_NP
import ensemble as REF_T

X3 = np.array([[-0.6, 0.4, 0.0, 0.0], [0.2, -0.8, 0.0, 0.0], [0.8, 0.6, 0.0, 0.0]])
GEN = np.random.default_rng(12)


def test_couche_forme_et_valeurs():
    X, W, b = GEN.normal(size=(5, 4)), GEN.normal(size=(3, 4)), GEN.normal(size=3)
    Z = MOI.couche(X, W, b)
    assert Z.shape == (5, 3), "la sortie doit avoir une ligne par point et une colonne par neurone"
    assert np.allclose(Z, REF_NP.couche(X, W, b), rtol=0, atol=1e-12), "valeurs differentes : transposee ou biais ?"


def test_couche_carree_attrape_la_transposee():
    """Sur une couche carree, oublier .T ne leve aucune erreur de forme : on compare aux valeurs."""
    X, W, b = GEN.normal(size=(4, 3)), GEN.normal(size=(3, 3)), GEN.normal(size=3)
    assert np.allclose(MOI.couche(X, W, b), X @ W.T + b, rtol=0, atol=1e-12), "couche carree fausse : as-tu bien X @ W.T ?"


def test_couche_refuse_les_mauvaises_formes():
    with pytest.raises(AssertionError):
        MOI.couche(np.zeros((5, 3)), np.zeros((2, 4)), np.zeros(2))     # 3 colonnes contre 4 entrees
    with pytest.raises(AssertionError):
        MOI.couche(np.zeros((5, 4)), np.zeros((2, 4)), np.zeros(3))     # 3 biais pour 2 neurones


def test_aller_mini_reseau_du_cours():
    """Le mini-reseau 4 -> 3 -> 2 de N1-N2 : sortie connue du cours."""
    W1 = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [1.0, -1.0, 0, 0]]); b1 = np.array([0, 0.5, 0])
    W2 = np.array([[2.0, 1.0, 0], [0, 0, 1.0]]); b2 = np.array([0, -1.0])
    S = MOI.aller(X3, [(W1, b1), (W2, b2)])
    assert S.shape == (3, 2)
    assert abs(S[0, 0] - (-0.357801)) < 1e-6 and abs(S[0, 1] - (-1.761594)) < 1e-6, "point 1 different du cours (N2, etape 3)"


def test_aller_pas_d_activation_en_sortie():
    couches = REF_T.poids_numpy(REF_T.creer_membre(5))
    S = MOI.aller(X3 * 3, couches)
    assert np.allclose(S, REF_NP.aller(X3 * 3, couches), rtol=0, atol=1e-12), "tanh applique sur la derniere couche ?"


def test_aller_respecte_l_activation_demandee():
    couches = REF_T.poids_numpy(REF_T.creer_membre(5))
    S = MOI.aller(X3, couches, activation=REF_NP.identite)
    assert np.allclose(S, REF_NP.aller(X3, couches, activation=REF_NP.identite), rtol=0, atol=1e-12)


def test_creer_membre_structure():
    m = MOI.creer_membre(0)
    assert isinstance(m, nn.Sequential)
    assert [type(x) for x in m] == [nn.Linear, nn.Tanh, nn.Linear, nn.Tanh, nn.Linear], "ordre des modules"
    assert all(p.dtype == torch.float64 for p in m.parameters()), "as-tu oublie .to(torch.float64) ?"
    assert sum(p.numel() for p in m.parameters()) == 4610


def test_creer_membre_meme_tirage_que_le_depot():
    """Meme graine, meme construction => memes poids que src/ensemble.py."""
    a = [p.detach().numpy() for p in MOI.creer_membre(3).parameters()]
    r = [p.detach().numpy() for p in REF_T.creer_membre(3).parameters()]
    assert all(np.array_equal(x, y) for x, y in zip(a, r)), "graine non appliquee, ou modules crees dans un autre ordre"


def test_creer_membre_refuse_une_graine_non_entiere():
    with pytest.raises(AssertionError):
        MOI.creer_membre("0")


def test_livrable_ta_version_numpy_egale_ta_version_torch():
    """Le livrable du carnet, entierement avec TON code : meme sortie a 1e-12 sur 3 points."""
    m = MOI.creer_membre(0)
    couches = [(x.weight.detach().numpy(), x.bias.detach().numpy()) for x in m if isinstance(x, nn.Linear)]
    with torch.no_grad():
        S_t = m(torch.as_tensor(X3)).numpy()
    S_np = MOI.aller(X3, couches)
    assert np.max(np.abs(S_np - S_t)) / np.max(np.abs(S_t)) < 1e-12
