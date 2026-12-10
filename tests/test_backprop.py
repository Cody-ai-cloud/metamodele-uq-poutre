"""tests/test_backprop.py (lot L13) -- la retropropagation NumPy de src/backprop_numpy.py.

Trois oracles, aucun ne partage de ligne avec le retour teste :
  1. le mini-reseau 2 -> 3 -> 1 recalcule ici a la main, avec math.tanh, sans NumPy matriciel ;
  2. les differences finies centrees (n'appellent que mlp_numpy.aller) ;
  3. torch.autograd sur le meme membre de M2 (ensemble.creer_membre).
Tolerances choisies au-dessus d'une borne (lot L5) :
  differences finies, h = 1e-5 : troncature ~ h^2 ~ 1e-10, arrondi ~ 2e-16 |J| / h ~ 2e-11 -> 1e-6 (critere du carnet) ;
  autograd float64 : meme suite d'operations a l'ordre pres, arrondi ~ 1e-14 -> 1e-12.
"""
import math
import numpy as np
import pytest
import torch

import backprop_numpy as B
import ensemble as E
import mlp_numpy as M

# le mini-reseau du cours (§N3) : 2 entrees, 3 neurones caches, 1 sortie
x = [0.5, -1.0]
W1 = [[0.2, -0.4], [0.7, 0.1], [-0.3, 0.5]]
b1 = [0.1, 0.0, -0.2]
W2 = [0.6, -0.5, 0.3]
b2 = 0.05
y = 1.0
MINI = [(np.array(W1), np.array(b1)), (np.array([W2]), np.array([b2]))]


def mini_a_la_main():
    """La retropropagation du cours, ecrite scalaire par scalaire."""
    z = [W1[q][0] * x[0] + W1[q][1] * x[1] + b1[q] for q in range(3)]
    t = [math.tanh(v) for v in z]
    s = sum(W2[q] * t[q] for q in range(3)) + b2
    dS = s - y                                           # J = (s - y)^2 / 2, N = 1
    dW2 = [dS * t[q] for q in range(3)]
    dt = [dS * W2[q] for q in range(3)]
    dz = [dt[q] * (1.0 - t[q] ** 2) for q in range(3)]
    dW1 = [[dz[q] * x[j] for j in range(2)] for q in range(3)]
    return dW1, dz, dW2, dS


def test_mini_reseau_egal_au_calcul_a_la_main():
    dW1, db1, dW2, db2 = mini_a_la_main()
    S, memo = B.aller_memo(np.array([x]), MINI)
    J, dS = B.perte_quadratique(S, np.array([[y]]))
    (gW1, gb1), (gW2, gb2) = B.retour(dS, MINI, memo)
    assert np.allclose(gW1, dW1, rtol=0, atol=1e-15)
    assert np.allclose(gb1, db1, rtol=0, atol=1e-15)
    assert np.allclose(gW2, [dW2], rtol=0, atol=1e-15)
    assert np.allclose(gb2, [db2], rtol=0, atol=1e-15)


def test_formes_des_gradients_egales_aux_formes_des_poids():
    couches = E.poids_numpy(E.creer_membre(0))
    X = np.random.default_rng(1).uniform(-1, 1, (7, 4))
    J, grads = B.perte_et_gradient(X, np.zeros((7, 2)), couches)
    assert [(g.shape, gb.shape) for g, gb in grads] == [(W.shape, b.shape) for W, b in couches]


def test_le_memo_garde_l_entree_de_chaque_couche():
    couches = E.poids_numpy(E.creer_membre(0))
    X = np.random.default_rng(2).uniform(-1, 1, (5, 4))
    S, memo = B.aller_memo(X, couches)
    assert [m.shape for m in memo] == [(5, 4), (5, 64), (5, 64)]
    assert np.array_equal(memo[0], X)
    assert np.array_equal(memo[1], np.tanh(M.couche(X, *couches[0])))
    assert np.array_equal(S, M.aller(X, couches))         # meme aller que l'oracle de L12


def test_aplatir_puis_deplier_rend_les_memes_poids():
    couches = E.poids_numpy(E.creer_membre(3))
    v = B.aplatir(couches)
    assert v.size == 4610
    for (W, b), (W2_, b2_) in zip(couches, B.deplier(v, couches)):
        assert np.array_equal(W, W2_) and np.array_equal(b, b2_)


@pytest.mark.parametrize("graine", [0, 1])
def test_gradient_checking_centre_membre_m2(graine):
    """Le livrable du lot : erreur relative globale < 1e-6 sur les 4 610 poids."""
    couches = E.poids_numpy(E.creer_membre(graine))
    rng = np.random.default_rng(10 + graine)
    X, Cible = rng.uniform(-1, 1, (20, 4)), rng.normal(size=(20, 2))
    J, grads = B.perte_et_gradient(X, Cible, couches)
    err = B.erreur_relative_globale(B.aplatir(grads), B.gradient_df(X, Cible, couches, h=1e-5))
    assert err < 1e-6, err


def test_egal_a_torch_autograd():
    membre = E.creer_membre(0)
    rng = np.random.default_rng(4)
    X, Cible = rng.uniform(-1, 1, (50, 4)), rng.normal(size=(50, 2))
    J, grads = B.perte_et_gradient(X, Cible, E.poids_numpy(membre))
    membre.zero_grad()
    Jt = 0.5 * ((membre(torch.as_tensor(X)) - torch.as_tensor(Cible)) ** 2).sum() / 50
    Jt.backward()
    g_t = np.concatenate([np.concatenate([m.weight.grad.numpy().ravel(), m.bias.grad.numpy().ravel()])
                          for m in membre if isinstance(m, torch.nn.Linear)])
    assert abs(float(Jt.detach()) - J) < 1e-12
    assert B.erreur_relative_globale(B.aplatir(grads), g_t) < 1e-12


def test_erreur_par_composante_utilise_le_plancher():
    """Une pente quasi nulle ne doit pas faire exploser l'erreur relative (lot L13, §N5)."""
    g_an, g_df = np.array([1e-12, 1.0]), np.array([2e-12, 1.0])
    e = B.erreur_relative_composantes(g_an, g_df, plancher=1e-6)
    assert np.allclose(e, [1e-6, 0.0], rtol=1e-12, atol=0)
    assert B.erreur_relative_composantes(g_an, g_df, plancher=0.0)[0] == pytest.approx(0.5)


def test_gradient_checking_sur_le_vrai_jeu():
    """Le meme contrat sur les vrais points du plan d'experience (train_N50_g0), cible = f1 centre-reduit."""
    from pathlib import Path
    doe = Path(__file__).resolve().parent.parent / "data" / "doe.npz"
    if not doe.exists():
        pytest.skip("data/doe.npz absent")
    d = np.load(doe)
    U, f = d["train_N50_g0_U"], d["train_N50_g0_y"]
    Cible = np.column_stack([(f - f.mean()) / f.std(), np.zeros(len(f))])
    couches = E.poids_numpy(E.creer_membre(0))
    J, grads = B.perte_et_gradient(U, Cible, couches)
    err = B.erreur_relative_globale(B.aplatir(grads), B.gradient_df(U, Cible, couches, h=1e-5))
    assert err < 1e-6, err
