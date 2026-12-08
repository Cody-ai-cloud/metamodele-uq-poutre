"""tests/test_reseau.py (lot L12) -- le membre de M2 : formes, comptage, calcul aller, paquets.

Oracle : src/mlp_numpy.py, qui n'importe pas PyTorch. Le reseau teste vient de src/ensemble.py.
Tolerances : relatives a max|S| (la plus grande sortie), et choisies AU-DESSUS d'une borne
d'arrondi, pas au-dessous de l'ecart observe (lot L5).
  float64 : arrondi unitaire 2^-53 ~ 1,1e-16 ; 3 couches x 65 termes x 2^-53 ~ 2e-14  -> tolerance 1e-12.
  float32 : arrondi unitaire 2^-24 ~ 6,0e-8  ; 3 couches x 65 termes x 2^-24 ~ 1,2e-5 -> tolerance 1e-4.
"""
import math
import numpy as np
import pytest
import torch
from torch import nn

import ensemble as E
import mlp_numpy as M

# trois points du domaine (batch de 3 exemples, livrable du lot L12), shape (3, 4)
X3 = np.array([[-0.6, 0.4, 0.0, 0.0],
               [0.2, -0.8, 0.0, 0.0],
               [0.8, 0.6, 0.0, 0.0]])
# quatre coins de la coquille S3 (||u||_inf = 2), pour les tests "loin des donnees"
COINS = np.array([[2.0, 2.0, 2.0, 2.0], [-2.0, -2.0, -2.0, -2.0],
                  [2.0, -2.0, 2.0, -2.0], [-2.0, 2.0, -2.0, 2.0]])


def sortie_torch(membre, X):
    p = next(membre.parameters())
    with torch.no_grad():
        return membre(torch.as_tensor(X, dtype=p.dtype)).numpy().astype(np.float64)


def ecart_relatif(A, b):
    return float(np.max(np.abs(A - b)) / np.max(np.abs(b)))


def test_formes_des_poids_et_biais():
    formes = [(W.shape, b.shape) for W, b in E.poids_numpy(E.creer_membre(0))]
    assert formes == [((64, 4), (64,)), ((64, 64), (64,)), ((2, 64), (2,))]


def test_nombre_de_parametres():
    p_explicite = (4 * 64 + 64) + (64 * 64 + 64) + (64 * 2 + 2)       # 320 + 4160 + 130
    assert p_explicite == 4610
    assert M.nombre_parametres() == 4610
    assert E.nombre_parametres(E.creer_membre(0)) == 4610
    assert M.nombre_parametres((4, 3, 2)) == 23                      # mini-reseau de l'exemple


def test_numpy_egal_torch_float64_batch_de_3():
    """Le livrable du lot : meme sortie a 1e-6 pres sur 3 exemples. En float64 on exige 1e-12."""
    membre = E.creer_membre(0)
    S_np = M.aller(X3, E.poids_numpy(membre))
    S_t = sortie_torch(membre, X3)
    assert S_np.shape == S_t.shape == (3, 2)
    assert ecart_relatif(S_np, S_t) < 1e-12


def test_numpy_egal_torch_float32_dans_la_borne():
    """En float32, l'ecart reste dans la borne d'arrondi (1e-4), mais 1e-6 n'est pas garanti."""
    membre = E.creer_membre(0, dtype=torch.float32)
    S_np = M.aller(X3, E.poids_numpy(membre))
    assert ecart_relatif(S_np, sortie_torch(membre, X3)) < 1e-4


def test_boucles_egal_vectorise():
    couches = E.poids_numpy(E.creer_membre(3))
    S_vec = M.aller(X3, couches)
    S_bou = np.array(M.aller_boucles(X3, couches))
    assert ecart_relatif(S_bou, S_vec) < 1e-12


def test_sans_activation_le_reseau_est_affine():
    """L12-2 : identite partout => u -> W_eq u + b_eq, avec W_eq de forme (2, 4)."""
    couches = E.poids_numpy(E.creer_membre(1))
    W_eq, b_eq = M.affine_equivalente(couches)
    assert W_eq.shape == (2, 4) and b_eq.shape == (2,)
    S_id = M.aller(np.vstack([X3, COINS]), couches, activation=M.identite)
    assert ecart_relatif(np.vstack([X3, COINS]) @ W_eq.T + b_eq, S_id) < 1e-12
    # et le meme reseau AVEC tanh ne l'est pas
    S_tanh = M.aller(np.vstack([X3, COINS]), couches)
    assert ecart_relatif(np.vstack([X3, COINS]) @ W_eq.T + b_eq, S_tanh) > 1e-2


def test_tanh_dans_les_couches_cachees_seulement():
    membre = E.creer_membre(0)
    assert [type(m) for m in membre] == [nn.Linear, nn.Tanh, nn.Linear, nn.Tanh, nn.Linear]
    # comportement : une sortie non bornee est possible (impossible si tanh etait sur la sortie)
    with torch.no_grad():
        membre[-1].weight.mul_(50.0)
    assert np.max(np.abs(sortie_torch(membre, COINS))) > 1.0


def test_variance_positive_meme_loin_des_donnees():
    membre = E.creer_membre(2)
    with torch.no_grad():
        membre[-1].weight.mul_(20.0)                  # log sigma^2 tres negatif ou tres positif
    S = sortie_torch(membre, np.vstack([X3, COINS]))
    mu, log_var, var = M.deux_tetes(S)
    assert np.all(var > 0.0)
    assert np.allclose(np.log(var), log_var, rtol=0.0, atol=1e-12)


def test_tetes_dans_le_bon_ordre():
    S = np.array([[3.0, -1.0], [5.0, 0.5]])
    mu, log_var, var = M.deux_tetes(S)
    assert np.array_equal(mu, [3.0, 5.0]) and np.array_equal(log_var, [-1.0, 0.5])
    assert np.allclose(var, np.exp([-1.0, 0.5]), rtol=1e-15, atol=0.0)


def test_meme_graine_meme_reseau_autre_graine_autre_reseau():
    a, b, c = (E.poids_numpy(E.creer_membre(g)) for g in (7, 7, 8))
    assert all(np.array_equal(Wa, Wb) and np.array_equal(na, nb) for (Wa, na), (Wb, nb) in zip(a, b))
    assert not np.array_equal(a[0][0], c[0][0])


def test_paquets_une_epoque_voit_chaque_exemple_une_fois():
    N, taille = 400, 32
    U = np.arange(N * 4, dtype=float).reshape(N, 4)
    y = np.arange(N, dtype=float)                        # y = numero de l'exemple, pour le suivre
    chargeur = E.paquets(U, y, taille, graine=0)
    tailles, vus = [], []
    for Ub, yb in chargeur:
        assert Ub.shape[1] == 4 and Ub.shape[0] == yb.shape[0]
        tailles.append(len(yb))
        vus.extend(int(v) for v in yb)
    assert len(chargeur) == math.ceil(N / taille) == 13
    assert tailles == [32] * 12 + [16]
    assert sorted(vus) == list(range(N))                 # chacun exactement une fois
    assert vus[:taille] != list(range(taille))           # l'ordre est melange
    vus2 = [int(v) for _, yb in chargeur for v in yb]
    assert vus2 != vus                                   # une autre epoque, un autre ordre


def test_entree_mal_formee_refusee():
    membre = E.creer_membre(0)
    with pytest.raises(AssertionError):
        E.predire(membre, np.zeros(4))                   # un seul point sans dimension de paquet
    with pytest.raises(AssertionError):
        E.predire(membre, np.zeros((3, 3)))              # 3 composantes au lieu de 4
    mu, log_var = E.predire(membre, X3)
    assert mu.shape == log_var.shape == (3,)
