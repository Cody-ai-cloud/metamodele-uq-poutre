"""Les trois verifications du simulateur, en tests automatises.

C'est ce fichier qui rend le simulateur defendable devant un jury :
il atteste que le modele retrouve des resultats connus, et pas seulement
qu'il produit des nombres.

Lancer depuis la racine du projet :
    pytest -v
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from beam_fem import (  # noqa: E402
    BeamParams,
    assemble,
    f1,
    f1_cantilever_analytic,
    f1_pinned_free_analytic,
    k_theta_from_kappa,
    natural_frequencies,
)

BASE = BeamParams(m_p=0.0)
CLAMPED = replace(BASE, k_theta=k_theta_from_kappa(BASE, 1.0e8))
PINNED = replace(BASE, k_theta=0.0)


# --- Verification 1 : convergence en maillage ------------------------------

def test_mesh_convergence_is_monotone():
    """L'ecart au maillage le plus fin doit decroitre strictement avec n_elem."""
    ref = f1(CLAMPED, n_elem=100)
    errors = [abs(f1(CLAMPED, n_elem=ne) - ref) / ref for ne in (2, 5, 10, 20, 50)]
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse > fine, f"non monotone : {errors}"


def test_twenty_elements_is_enough():
    """20 elements doivent suffire a 0,1 % du maillage de reference."""
    ref = f1(CLAMPED, n_elem=100)
    assert abs(f1(CLAMPED, n_elem=20) - ref) / ref < 1e-3


# --- Verification 2 : limite console ---------------------------------------

def test_cantilever_limit_matches_analytic():
    """kappa -> infini, m_p = 0 : on doit retrouver beta_1 L = 1,8751."""
    analytic = f1_cantilever_analytic(CLAMPED)
    numeric = f1(CLAMPED, n_elem=20)
    assert abs(numeric - analytic) / analytic < 1e-3


# --- Verification 3 : limite appui simple-libre ----------------------------

def test_pinned_free_has_rigid_body_mode():
    """k_theta = 0 : un mode de rotation de corps rigide a frequence nulle.

    Le test porte sur omega^2 et non sur f. Le solveur renvoie des valeurs
    propres omega^2 ; une valeur propre quasi nulle entachee d'une erreur
    relative eps donne une erreur relative sqrt(eps) sur f = sqrt(omega^2)/2pi.
    Ici eps ~ 1e-11 sur omega^2 devient ~ 3e-6 sur f : tester f exigerait un
    seuil artificiellement large. On teste donc la grandeur que le solveur
    calcule reellement.
    """
    f = natural_frequencies(PINNED, n_elem=20, n_modes=2)
    ratio = (f[0] / f[1]) ** 2  # = omega_1^2 / omega_2^2
    assert ratio < 1e-9, f"pas de mode de corps rigide : {f}, ratio = {ratio:.2e}"


def test_pinned_free_first_elastic_mode_matches_analytic():
    """k_theta = 0 : le 2e mode doit donner beta_1 L = 3,9266."""
    f = natural_frequencies(PINNED, n_elem=20, n_modes=2)
    analytic = f1_pinned_free_analytic(PINNED)
    assert abs(f[1] - analytic) / analytic < 1e-3


# --- Garde-fous sur l'assemblage ------------------------------------------

def test_matrices_are_symmetric():
    K, M = assemble(CLAMPED, n_elem=20)
    assert np.allclose(K, K.T)
    assert np.allclose(M, M.T)


def test_mass_matrix_is_positive_definite():
    """Condition necessaire pour eigh(K, M)."""
    _, M = assemble(CLAMPED, n_elem=20)
    assert np.all(np.linalg.eigvalsh(M) > 0.0)


def test_expected_shape():
    n_elem = 20
    K, M = assemble(CLAMPED, n_elem=n_elem)
    assert K.shape == M.shape == (2 * n_elem + 1, 2 * n_elem + 1)


# --- La non-linearite que le metamodele doit apprendre --------------------

@pytest.mark.parametrize("exponent", range(-2, 8))
def test_f1_increases_with_joint_stiffness(exponent):
    """f_1 doit croitre avec kappa, de 0 (appui simple) vers la valeur console."""
    low = replace(BASE, k_theta=k_theta_from_kappa(BASE, 10.0 ** exponent))
    high = replace(BASE, k_theta=k_theta_from_kappa(BASE, 10.0 ** (exponent + 1)))
    assert f1(low) < f1(high)


def test_f1_stays_below_cantilever_value():
    """Une liaison souple ne peut pas rigidifier : f_1 est majoree par la console."""
    ceiling = f1_cantilever_analytic(BASE)
    for exponent in range(-2, 9):
        p = replace(BASE, k_theta=k_theta_from_kappa(BASE, 10.0 ** exponent))
        assert f1(p) <= ceiling * (1.0 + 1e-3)


# --- Effet de la masse ponctuelle ----------------------------------------

def test_point_mass_lowers_frequency():
    light = replace(CLAMPED, m_p=0.0)
    heavy = replace(CLAMPED, m_p=0.2)
    assert f1(heavy) < f1(light)
