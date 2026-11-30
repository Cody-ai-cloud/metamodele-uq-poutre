"""Porte du 1er decembre, critere 3 : la moitie NUMERIQUE du controle.

ATTENTION, ce que ce fichier n'est pas. Il VERIFIE les deux identites telles
qu'elles sont enoncees dans la spec (et dans R&W, annexe A.3.1, eq. A.14-A.15,
page imprimee 202, ou elles sont donnees SANS demonstration). Il ne les demontre
pas, et il ne contient aucun element de leur demonstration.

Le critere de la porte est "les redériver sans notes, a voix haute". Ces tests
qui passent ne prouvent rien a ce sujet : ils prouvent seulement que la version
que tu as ecrite dans le code est la bonne. Les deux choses sont a faire.
"""
import numpy as np
import pytest

N = 6
RNG = np.random.default_rng(20261130)


def famille_spd(psi, B, C):
    """A(psi) = B^T B + I + psi C, symetrique definie positive pour psi petit.

    Construite et non tiree au hasard : une matrice tiree au hasard peut etre
    mal conditionnee, et l'echec serait alors imputable au conditionnement.
    """
    A = B.T @ B + np.eye(len(B)) + psi * C
    return 0.5 * (A + A.T)


@pytest.fixture(scope="module")
def famille():
    B = RNG.normal(size=(N, N))
    C = RNG.normal(size=(N, N))
    C = 0.5 * (C + C.T)
    return B, C


def dA_dpsi(C):
    """La derivee de A par rapport a psi est C, par construction de la famille."""
    return C


# ------------------------------------------------- identite sur log|K|
def test_derivee_du_log_determinant(famille):
    B, C = famille
    psi, h = 0.3, 1e-5
    A = famille_spd(psi, B, C)
    attendu = np.trace(np.linalg.solve(A, dA_dpsi(C)))
    plus = np.linalg.slogdet(famille_spd(psi + h, B, C))[1]
    moins = np.linalg.slogdet(famille_spd(psi - h, B, C))[1]
    mesure = (plus - moins) / (2 * h)
    err = abs(mesure - attendu) / abs(attendu)
    assert err < 1e-6, f"ecart relatif {err:.2e} (attendu {attendu:.8f}, mesure {mesure:.8f})"


def test_le_log_determinant_passe_par_cholesky(famille):
    """log|A| = 2 sum log L_ii : c'est la forme qui sera utilisee au lot L9,
    et elle doit coincider avec slogdet a l'arrondi machine pres."""
    B, C = famille
    A = famille_spd(0.3, B, C)
    L = np.linalg.cholesky(A)
    assert abs(2 * np.sum(np.log(np.diag(L))) - np.linalg.slogdet(A)[1]) < 1e-10


# --------------------------------------------- identite sur l'inverse
def test_derivee_de_l_inverse(famille):
    B, C = famille
    psi, h = 0.3, 1e-5
    A = famille_spd(psi, B, C)
    Ainv = np.linalg.inv(A)
    attendu = -Ainv @ dA_dpsi(C) @ Ainv
    mesure = (np.linalg.inv(famille_spd(psi + h, B, C))
              - np.linalg.inv(famille_spd(psi - h, B, C))) / (2 * h)
    err = np.max(np.abs(mesure - attendu)) / np.max(np.abs(attendu))
    assert err < 1e-6, f"ecart relatif max {err:.2e}"


def test_le_signe_est_bien_negatif(famille):
    """Garde-fou : avec le signe oppose, l'ecart serait de l'ordre de 2."""
    B, C = famille
    psi, h = 0.3, 1e-5
    A = famille_spd(psi, B, C)
    Ainv = np.linalg.inv(A)
    faux = +Ainv @ dA_dpsi(C) @ Ainv
    mesure = (np.linalg.inv(famille_spd(psi + h, B, C))
              - np.linalg.inv(famille_spd(psi - h, B, C))) / (2 * h)
    assert np.max(np.abs(mesure - faux)) / np.max(np.abs(faux)) > 1.0


# ------------------------------- le test de maitrise L2-4 : le choix de h
def test_le_pas_de_difference_finie_a_un_optimum(famille):
    """Pourquoi pas h = 1e-12. L'erreur est en O(h^2) par troncature a gauche,
    et en O(eps/h) par annulation catastrophique a droite : elle est en V."""
    B, C = famille
    psi = 0.3
    A = famille_spd(psi, B, C)
    attendu = np.trace(np.linalg.solve(A, dA_dpsi(C)))
    err = {}
    for h in (1e-1, 1e-3, 1e-5, 1e-8, 1e-12):
        p = np.linalg.slogdet(famille_spd(psi + h, B, C))[1]
        m = np.linalg.slogdet(famille_spd(psi - h, B, C))[1]
        err[h] = abs((p - m) / (2 * h) - attendu) / abs(attendu)
    assert err[1e-3] < err[1e-1], "la troncature doit dominer aux grands h"
    assert err[1e-12] > err[1e-5], "l'annulation doit dominer aux petits h"
    assert err[1e-12] > 1e-4, f"h=1e-12 devrait etre franchement mauvais : {err[1e-12]:.2e}"
    assert min(err.values()) == err[1e-5] or err[1e-5] < 1e-8
