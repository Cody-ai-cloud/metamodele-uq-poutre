"""tests/test_entrainement.py (lot L14) -- la perte NLL gaussienne et la boucle d'entrainement de M2.

Oracles, aucun ne partage de ligne avec le code teste :
  1. torch.nn.GaussianNLLLoss (la perte de bibliotheque qu'on n'utilise PAS dans src/) ;
  2. l'exemple a 3 points recalcule ici avec math.log / math.exp, hors de PyTorch ;
  3. les formules des pentes ecrites a la main (page L14, demonstration D2) contre autograd ;
  4. torch.optim.Adam lui-meme pour la propriete du premier pas (chaque poids bouge de lr).
Les tests d'entrainement tournent sur des jeux courts (quelques dizaines d'epoques) : ils
verifient des PROPRIETES (decroissance, positivite, absence de divergence), pas un chiffre.
"""
import math

import numpy as np
import pytest
import torch

import ensemble as E


@pytest.fixture(scope="module")
def donnees():
    from pathlib import Path
    d = np.load(Path(__file__).resolve().parents[1] / "data" / "doe.npz")
    U, y = d["train_N100_g0_U"], d["train_N100_g0_y"]
    Ua, ya, Uv, yv = E.separer_validation(U, y, part=0.2, graine=0)
    ta, yb, sy = E.centrer_reduire(ya)
    return Ua, ta, Uv, (yv - yb) / sy, yb, sy


# ---------------------------------------------------------------- la perte (etape c)
def test_perte_contre_gaussiannllloss():
    g = torch.Generator().manual_seed(0)
    mu = torch.randn(50, generator=g, dtype=torch.float64)
    s = torch.randn(50, generator=g, dtype=torch.float64)
    y = torch.randn(50, generator=g, dtype=torch.float64)
    ref = torch.nn.GaussianNLLLoss(reduction="mean")(mu, y, torch.exp(s))
    assert float(E.nll_gaussienne(mu, s, y).mean()) == pytest.approx(float(ref), rel=1e-12, abs=1e-12)


def test_perte_exemple_a_trois_points():
    """Le paquet de la page (§5) : valeurs recalculees avec math, hors de PyTorch."""
    yt, mu, s = [0.5, -1.0, 2.0], [0.3, -0.6, 0.5], [-1.0, 0.0, 0.5]
    attendu = [0.5 * si + 0.5 * (yi - mi) ** 2 * math.exp(-si) for yi, mi, si in zip(yt, mu, s)]
    t = lambda v: torch.tensor(v, dtype=torch.float64)
    Ji = E.nll_gaussienne(t(mu), t(s), t(yt))
    assert Ji.tolist() == pytest.approx(attendu, rel=1e-14)
    assert float(Ji.mean()) == pytest.approx(sum(attendu) / 3, rel=1e-14)


def test_pentes_a_la_main_contre_autograd():
    """D2 : dJ/dmu_i = -(y_i - mu_i) e^{-s_i} / N_b ; dJ/ds_i = (1 - (y_i - mu_i)^2 e^{-s_i}) / (2 N_b)."""
    g = torch.Generator().manual_seed(1)
    n = 7
    mu = torch.randn(n, generator=g, dtype=torch.float64, requires_grad=True)
    s = torch.randn(n, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(n, generator=g, dtype=torch.float64)
    E.nll_gaussienne(mu, s, y).mean().backward()
    r, e = (y - mu).detach(), torch.exp(-s.detach())
    assert torch.allclose(mu.grad, -r * e / n, rtol=1e-12, atol=0)
    assert torch.allclose(s.grad, (1 - r ** 2 * e) / (2 * n), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("r", [0.05, 0.4, 2.0])
def test_minimum_en_s_vaut_log_r2(r):
    """D3 : a residu fixe, J(s) est minimale en s = log r^2, c'est-a-dire sigma^2 = r^2."""
    s_opt = math.log(r * r)
    J = lambda s: float(E.nll_gaussienne(torch.tensor([0.0], dtype=torch.float64),
                                         torch.tensor([s], dtype=torch.float64),
                                         torch.tensor([r], dtype=torch.float64))[0])
    h = 1e-4
    assert J(s_opt - h) > J(s_opt) < J(s_opt + h)
    assert J(s_opt) == pytest.approx(0.5 * math.log(r * r) + 0.5, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------- les formes (point L14-4)
def test_cible_en_colonne_refusee():
    mu = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(AssertionError):
        E.nll_gaussienne(mu, mu, torch.zeros(4, 1, dtype=torch.float64))


def test_boucle_refuse_les_mauvaises_formes(donnees):
    Ua, ta, Uv, tv, _, _ = donnees
    with pytest.raises(AssertionError):
        E.entrainer(E.creer_membre(0), Ua[:, :3], ta, Uv, tv, n_epoques=1)
    with pytest.raises(AssertionError):
        E.entrainer(E.creer_membre(0), Ua, ta.reshape(-1, 1), Uv, tv, n_epoques=1)


# ---------------------------------------------------------------- centrer-reduire
def test_centrer_reduire():
    y = np.array([2.0, 4.0, 9.0, 1.0])
    yt, yb, sy = E.centrer_reduire(y)
    assert yb == pytest.approx(4.0) and sy == pytest.approx(math.sqrt(9.5))
    assert yt.mean() == pytest.approx(0.0, abs=1e-15) and yt.std() == pytest.approx(1.0)


# ---------------------------------------------------------------- la boucle (etapes d, e, f)
def test_zero_grad_oublie_additionne_les_pentes():
    m = E.creer_membre(0)
    X = torch.linspace(-1, 1, 40, dtype=torch.float64).reshape(10, 4)
    t = torch.linspace(-1, 1, 10, dtype=torch.float64)
    def un_retour():
        S = m(X); E.nll_gaussienne(S[:, 0], S[:, 1], t).mean().backward()
    un_retour(); g1 = m[0].weight.grad.clone()
    un_retour()                                   # pas de zero_grad entre les deux
    assert torch.allclose(m[0].weight.grad, 2 * g1, rtol=1e-12, atol=0)


def test_perte_decroit_et_sigma_positif(donnees):
    Ua, ta, Uv, tv, yb, sy = donnees
    m = E.creer_membre(0)
    r = E.entrainer(m, Ua, ta, Uv, tv, n_epoques=40, patience=10 ** 9)
    assert r["hist"]["app"][-1] < r["hist"]["app"][0] - 0.5
    mu, sg = E.predire_hz(m, Uv, yb, sy)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sg)) and np.all(sg > 0)


def test_arret_anticipe_rend_le_meilleur_etat(donnees):
    Ua, ta, Uv, tv, _, _ = donnees
    m = E.creer_membre(0)
    r = E.entrainer(m, Ua, ta, Uv, tv, n_epoques=400, patience=15)
    Xv, tv_ = torch.as_tensor(Uv), torch.as_tensor(tv)
    assert E.perte_moyenne(m, Xv, tv_) == pytest.approx(r["val_meilleure"], rel=1e-12)
    assert r["val_meilleure"] == min(r["hist"]["val"])
    assert r["n_epoques"] <= r["epoque_meilleure"] + 15 + 1


@pytest.mark.parametrize("graine", [0, 1, 2, 3, 4])
def test_cinq_graines_sans_divergence(donnees, graine):
    Ua, ta, Uv, tv, _, _ = donnees
    r = E.entrainer(E.creer_membre(graine), Ua, ta, Uv, tv, n_epoques=40, patience=10 ** 9, graine=graine)
    assert not r["diverge"]
    assert all(math.isfinite(v) for v in r["hist"]["app"] + r["hist"]["val"])
    assert r["hist"]["val"][-1] < r["hist"]["val"][0]


def test_premier_pas_d_adam_vaut_lr():
    """Apres correction de biais, le premier pas d'Adam deplace chaque poids de lr * g/(|g| + eps)."""
    m = E.creer_membre(0)
    w0 = [p.detach().clone() for p in m.parameters()]
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X = torch.linspace(-1, 1, 40, dtype=torch.float64).reshape(10, 4)
    t = torch.linspace(-1, 1, 10, dtype=torch.float64)
    opt.zero_grad(); S = m(X); E.nll_gaussienne(S[:, 0], S[:, 1], t).mean().backward(); opt.step()
    for p, q in zip(m.parameters(), w0):
        g = p.grad
        attendu = 1e-3 * g.abs() / (g.abs() + 1e-8)
        assert torch.allclose((p.detach() - q).abs(), attendu, rtol=1e-6, atol=1e-15)
