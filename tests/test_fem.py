"""Porte du 1er decembre, critere 1 : les trois verifications du simulateur,
en tests automatises et non en cellules de notebook.

Version de reference. Si tu as deja un test_fem.py du lot L5, garde le tien et
compare la LISTE DES ASSERTIONS : celle-ci integre les lecons de L5 (racines
recalculees, critere sans dimension pour le mode de corps rigide, assertion de
symetrie explicite, oracle sans code partage).
"""
import numpy as np
import pytest

from beam_fem import f1, freqs, assemble
from verification import (etude_convergence, controle_solution_analytique,
                          controle_limite_basse, racine_console, racine_appui_libre,
                          frequence_analytique, K_CLAMP)

E0, T0 = 71e9, 3.0


# ---------------------------------------------------------------- integrite
def test_matrices_symetriques():
    """scipy.linalg.eigh ne lit qu'un seul triangle : une faute de signe dans
    l'autre triangle est strictement invisible sur les valeurs propres."""
    for ne in (2, 7, 20):
        K, M = assemble(ne, E0, T0, 1e3, 0.05)
        assert np.array_equal(K, K.T), f"K non symetrique a ne={ne}"
        assert np.array_equal(M, M.T), f"M non symetrique a ne={ne}"


def test_dimensions_apres_conditions_limites():
    for ne in (5, 10, 20):
        K, M = assemble(ne, E0, T0, 1e3, 0.0)
        assert K.shape == M.shape == (2 * (ne + 1) - 1, 2 * (ne + 1) - 1)


# ------------------------------------------------- controle 1 : convergence
def test_convergence_maillage():
    conv = etude_convergence()
    ecarts = [l["ecart_relatif"] for l in conv["lignes"]]
    assert ecarts[0] > ecarts[2] > ecarts[3], "l'ecart ne decroit pas avec le raffinement"
    var = conv["lignes"][-1]["variation_relative"]
    assert var < 1e-4, f"pas de stabilisation entre 20 et 50 elements : {var:.2e}"


# ------------------------------------------ controle 2 : solution analytique
def test_solution_analytique_console():
    r = controle_solution_analytique(ne=20)
    assert r["ecart_relatif"] < 1e-3, f"ecart {r['ecart_relatif']:.2e} a 20 elements"


def test_racine_recalculee_et_non_tabulee():
    """1,8751 est un arrondi. Comme f ~ (beta L)^2, il plafonne tout ecart
    mesurable : inutile d'exiger mieux que cet arrondi contre une valeur arrondie."""
    exacte = racine_console()
    plafond = 2 * abs(exacte - 1.8751) / exacte
    assert abs(exacte - 1.8751) < 1e-4
    assert plafond > 4e-6, "le plafond d'arrondi doit etre annonce dans le rapport"


def test_echelle_en_epaisseur():
    """Oracle independant : a EI/rho A ~ t^2, la frequence est proportionnelle a t."""
    a = f1(E0, 2.0, K_CLAMP, 0.0, ne=20)
    b = f1(E0, 4.0, K_CLAMP, 0.0, ne=20)
    assert abs(b / a - 2.0) < 1e-3


def test_echelle_en_module():
    """f ~ sqrt(E) : doubler E multiplie la frequence par sqrt(2)."""
    a = f1(E0, T0, K_CLAMP, 0.0, ne=20)
    b = f1(2 * E0, T0, K_CLAMP, 0.0, ne=20)
    assert abs(b / a - np.sqrt(2.0)) < 1e-3


# ------------------------------------------------ controle 3 : limite basse
def test_mode_corps_rigide_critere_sans_dimension():
    """Critere f1/f2 et non un seuil en Hz : un seuil absolu serait plus serre
    que la borne de bruit de la resolution propre et ne tiendrait que par chance."""
    r = controle_limite_basse()
    assert r["rapport"] < 1e-4, f"pas de mode de corps rigide : f1/f2 = {r['rapport']:.2e}"


def test_premier_mode_elastique_appui_libre():
    r = controle_limite_basse()
    assert r["ecart_relatif_f2"] < 1e-3, f"ecart {r['ecart_relatif_f2']:.2e}"
    assert abs(r["beta_L"] - 3.9266) < 1e-4


# -------------------------------------------------- comportement d'ensemble
def test_monotonie_en_k_theta():
    """La reponse doit etre croissante en raideur de liaison sur tout le domaine."""
    lk = np.linspace(-2.5, 7.5, 40)
    v = [f1(E0, T0, 10.0**x, 0.05, ne=20) for x in lk]
    assert all(v[i + 1] >= v[i] - 1e-9 for i in range(len(v) - 1)), "f1 non croissante en k_theta"


def test_asymptotes_de_la_sigmoide():
    bas = f1(E0, T0, 10.0**-2.5, 0.0, ne=20)
    haut = f1(E0, T0, 10.0**7.5, 0.0, ne=20)
    ref = frequence_analytique(racine_console(), E0, T0)
    assert bas < 0.05 * ref, "l'asymptote basse ne tend pas vers le mode de corps rigide"
    assert abs(haut - ref) / ref < 1e-3, "l'asymptote haute ne rejoint pas la console"


def test_positivite_et_masse_de_bout():
    """Ajouter de la masse en bout baisse la frequence, toujours."""
    sans = f1(E0, T0, 1e3, 0.0, ne=20)
    avec = f1(E0, T0, 1e3, 0.20, ne=20)
    assert 0.0 <= avec < sans
