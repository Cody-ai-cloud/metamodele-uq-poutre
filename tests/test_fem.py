"""Porte du 1er decembre, critere 1 : les trois verifications du simulateur.

Ecrit contre l'interface de src/beam_fem.py (lot L4) :
    f1(k_theta, t, E, m_p, n_e=20)   ->  t en METRES, E en PASCALS
    frequencies(..., n_modes=None)
    assemble(n_e, L, EI, rhoA)  puis  apply_boundary_conditions(K, M, n_e, k_theta, m_p)
"""
import numpy as np
import pytest

from beam_fem import (f1, f1_batch, frequencies, assemble, apply_boundary_conditions,
                      section_properties, kappa, k_theta_from_kappa,
                      f1_cantilever_analytic, BETA_L_CANTILEVER, BETA_L_PINNED_FREE,
                      L_DEFAULT, B_DEFAULT, RHO_DEFAULT)
from verification import (etude_convergence, controle_solution_analytique,
                          controle_limite_basse, controle_croise_des_references,
                          racine_console, racine_appui_libre, frequence_analytique,
                          raideur_encastrement)

T0, E0 = 3e-3, 71e9          # t en metres, E en pascals


# ============ controle croise : l'oracle ne doit pas partager de code ========
def test_constantes_tabulees_contre_racines_recalculees():
    """beam_fem code BETA_L en dur ; verification.py les recalcule par brentq,
    sans aucune ligne commune. C'est ce qui rend l'oracle legitime."""
    c = controle_croise_des_references()
    assert c["racine_console"]["ecart_relatif"] < 1e-14
    assert c["racine_appui"]["ecart_relatif"] < 1e-14


def test_references_analytiques_des_deux_voies():
    """f1_cantilever_analytic de beam_fem contre la reference independante.
    Une erreur dans section_properties decalerait les deux ensemble si elles
    partageaient du code : ici elles n'en partagent pas."""
    c = controle_croise_des_references()
    assert c["f_console"]["ecart_relatif"] < 1e-12
    assert c["f_appui"]["ecart_relatif"] < 1e-12


def test_section_properties():
    A, I = section_properties(B_DEFAULT, T0)
    assert A == pytest.approx(B_DEFAULT * T0)
    assert I == pytest.approx(B_DEFAULT * T0**3 / 12.0)


# ======================== integrite de l'assemblage =========================
def test_matrices_symetriques():
    """eigh ne lit qu'un seul triangle : une faute de signe dans l'autre est
    strictement invisible sur les valeurs propres."""
    A, I = section_properties(B_DEFAULT, T0)
    for n_e in (2, 7, 20):
        K, M = assemble(n_e, L_DEFAULT, E0 * I, RHO_DEFAULT * A)
        assert np.array_equal(K, K.T) and np.array_equal(M, M.T)
        Kc, Mc = apply_boundary_conditions(K, M, n_e, 1e3, 0.05)
        assert np.array_equal(Kc, Kc.T) and np.array_equal(Mc, Mc.T)


def test_dimensions_avant_et_apres_conditions_limites():
    A, I = section_properties(B_DEFAULT, T0)
    for n_e in (5, 10, 20):
        K, M = assemble(n_e, L_DEFAULT, E0 * I, RHO_DEFAULT * A)
        assert K.shape == M.shape == (2 * (n_e + 1), 2 * (n_e + 1))
        Kc, Mc = apply_boundary_conditions(K, M, n_e, 1e3, 0.0)
        assert Kc.shape == Mc.shape == (2 * n_e + 1, 2 * n_e + 1), \
            "theta_0 doit rester libre : 2 n_e + 1 ddl, pas 2 n_e"


def test_k_theta_et_m_p_sur_les_bons_termes():
    """k_theta sur (theta_0, theta_0) et m_p sur le DEPLACEMENT du dernier noeud,
    jamais sur sa rotation. Un test de placement, pas de valeur."""
    n_e = 6
    A, I = section_properties(B_DEFAULT, T0)
    K, M = assemble(n_e, L_DEFAULT, E0 * I, RHO_DEFAULT * A)
    K0, M0 = apply_boundary_conditions(K, M, n_e, 0.0, 0.0)
    K1, M1 = apply_boundary_conditions(K, M, n_e, 1234.0, 0.77)
    dK, dM = K1 - K0, M1 - M0
    assert dK[0, 0] == pytest.approx(1234.0), "k_theta n'est pas sur theta_0"
    assert np.count_nonzero(dK) == 1
    assert dM[2 * n_e - 1, 2 * n_e - 1] == pytest.approx(0.77), "m_p mal place"
    assert np.count_nonzero(dM) == 1


# ===================== controle 1 : convergence en maillage =================
def test_convergence_maillage():
    conv = etude_convergence()
    e = [l["ecart_relatif"] for l in conv["lignes"]]
    assert e[0] > e[1] > e[2], "l'ecart ne decroit pas avec le raffinement"
    var = conv["lignes"][-1]["variation_relative"]
    assert var < 1e-4, f"pas de stabilisation entre 20 et 50 elements : {var:.2e}"


def test_le_maillage_de_generation_est_justifie():
    """n_e = 20 est la decision du lot L4 : elle doit tenir le critere de L5."""
    r = controle_solution_analytique(n_e=20)
    assert r["ecart_relatif"] < 1e-3


# ==================== controle 2 : solution analytique ======================
def test_solution_analytique_console():
    r = controle_solution_analytique(n_e=20)
    assert r["ecart_relatif"] < 1e-3, f"ecart {r['ecart_relatif']:.2e}"


def test_racine_recalculee_et_non_tabulee():
    """1,8751 est un arrondi, et comme f ~ (beta L)^2 il plafonne tout ecart
    mesurable : inutile d'exiger mieux que cet arrondi contre une valeur arrondie."""
    exacte = racine_console()
    assert abs(exacte - 1.8751) < 1e-4
    assert 2 * abs(exacte - 1.8751) / exacte > 4e-6


def test_echelle_en_epaisseur():
    """Oracle independant du FEM : A ~ t et I ~ t^3, donc f ~ t exactement."""
    k = 1e12
    a = f1(k, 2e-3, E0, 0.0, n_e=20)
    b = f1(k, 4e-3, E0, 0.0, n_e=20)
    assert b / a == pytest.approx(2.0, rel=1e-3)


def test_echelle_en_module():
    """f ~ sqrt(E)."""
    k = 1e12
    a = f1(k, T0, E0, 0.0, n_e=20)
    b = f1(k, T0, 2 * E0, 0.0, n_e=20)
    assert b / a == pytest.approx(np.sqrt(2.0), rel=1e-3)


# ======================= controle 3 : limite basse ==========================
def test_mode_corps_rigide_critere_sans_dimension():
    """f1/f2 et non un seuil en Hz : un seuil absolu serait plus serre que la
    borne de bruit de la resolution propre et ne tiendrait que par chance."""
    r = controle_limite_basse()
    assert r["rapport"] < 1e-4, f"pas de mode de corps rigide : {r['rapport']:.2e}"


def test_premier_mode_elastique_appui_libre():
    r = controle_limite_basse()
    assert r["ecart_relatif_f2"] < 1e-3, f"ecart {r['ecart_relatif_f2']:.2e}"
    assert abs(r["beta_L"] - 3.9266) < 1e-4
    assert abs(BETA_L_PINNED_FREE - racine_appui_libre()) < 1e-14


# ==================== comportement d'ensemble de la reponse =================
def test_monotonie_en_k_theta():
    """Croissante en raideur de liaison sur les dix decades du domaine dilate."""
    v = [f1(10.0**x, T0, E0, 0.05, n_e=20) for x in np.linspace(-2.5, 7.5, 40)]
    assert all(v[i + 1] >= v[i] - 1e-9 for i in range(len(v) - 1))


def test_asymptotes_de_la_sigmoide():
    ref = frequence_analytique(racine_console(), T0, E0)
    bas = f1(10.0**-2.5, T0, E0, 0.0, n_e=20)
    haut = f1(raideur_encastrement(T0, E0), T0, E0, 0.0, n_e=20)
    assert bas < 0.05 * ref, "l'asymptote basse ne tend pas vers le corps rigide"
    assert abs(haut - ref) / ref < 1e-3, "l'asymptote haute ne rejoint pas la console"


def test_masse_de_bout_baisse_la_frequence():
    sans = f1(1e3, T0, E0, 0.0, n_e=20)
    avec = f1(1e3, T0, E0, 0.20, n_e=20)
    assert 0.0 <= avec < sans


def test_f1_batch_coherent_avec_f1():
    """f1_batch est la porte d'entree du plan d'experience : elle doit coincider
    avec f1 appele en boucle, et refuser une forme autre que (N, 4)."""
    P = np.array([[1e2, 2.5e-3, 70e9, 0.05],
                  [1e4, 3.5e-3, 72e9, 0.00],
                  [1e0, 3.0e-3, 71e9, 0.20]])
    assert np.allclose(f1_batch(P), [f1(*p) for p in P], rtol=0, atol=0)
    with pytest.raises(AssertionError):
        f1_batch(np.zeros((3, 3)))


# ============== le groupement adimensionnel, et sa limite ===================
def test_kappa_est_un_invariant_exact_si_m_p_est_nul():
    """A m_p = 0, la frequence adimensionnelle f1/f_console ne depend QUE de
    kappa : deux epaisseurs differentes a kappa egal donnent le meme rapport."""
    for kap in (1.0, 10.0, 1e3):
        r = [f1(k_theta_from_kappa(kap, t, E0), t, E0, 0.0) / f1_cantilever_analytic(t, E0)
             for t in (2e-3, 4e-3)]
        assert r[0] == pytest.approx(r[1], rel=1e-6), f"kappa={kap} n'est pas invariant"


def test_kappa_ne_suffit_plus_des_que_m_p_est_non_nul():
    """Le garde-fou de la figure 3 du dossier. A kappa = 10 et m_p = 0,10 kg,
    passer t de 2 a 4 mm change la frequence adimensionnelle de 34 % : kappa
    seul ne resume pas la reponse, il faut aussi le rapport de masse gamma."""
    r = [f1(k_theta_from_kappa(10.0, t, E0), t, E0, 0.10) / f1_cantilever_analytic(t, E0)
         for t in (2e-3, 4e-3)]
    ecart = abs(r[1] - r[0]) / r[0]
    assert ecart > 0.25, f"variation attendue d'environ 34 %, mesuree {ecart*100:.1f} %"


def test_kappa_coherent_avec_sa_reciproque():
    for t in (2e-3, 3e-3, 4e-3):
        assert kappa(k_theta_from_kappa(42.0, t, E0), t, E0) == pytest.approx(42.0)
