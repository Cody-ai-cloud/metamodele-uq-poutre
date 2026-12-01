"""
tests/test_fem.py — Les trois verifications du simulateur.
Porte du 1er decembre : ce fichier doit passer au vert depuis un environnement recree.

    pytest -q

Les trois verifications demandees par la spec (§2, "Verification du simulateur") :
  1. convergence en maillage ;
  2. confrontation a la solution analytique de la console ;
  3. comportement a la limite basse de raideur de liaison.

Les classes suivantes ajoutent les garde-fous structurels : symetrie, definie-positivite,
dimensions, monotonie. Ils ne sont pas demandes, ils coutent une milliseconde, et ce sont
eux qui attrapent une erreur d'assemblage avant qu'elle ne devienne une frequence absurde.
"""
import numpy as np
import pytest
from scipy.linalg import eigh

from beam_fem import (
    BETA_L_CANTILEVER, BETA_L_PINNED_FREE, B_DEFAULT, L_DEFAULT, RHO_DEFAULT,
    apply_boundary_conditions, assemble, f1, f1_cantilever_analytic,
    f1_pinned_free_analytic, frequencies, k_theta_from_kappa, section_properties,
)

T_NOM, E_NOM, MP_NOM = 3.0e-3, 71.0e9, 0.10
N_E_REF = 20

# Emuler un encastrement parfait demande une raideur finie, choisie dans le creux de la
# courbe d'erreur en U : trop petite la liaison reste souple, trop grande le terme diagonal
# ecrase la matrice et le conditionnement ruine le resultat. kappa = 1e8 donne 1e-7 relatif ;
# kappa = 1e13 donnerait 4 %. Voir le cours du lot L4, section 4.
KAPPA_INF = 1.0e8


def _k_inf(t=T_NOM, E=E_NOM):
    return k_theta_from_kappa(KAPPA_INF, t, E)


def _matrices(n_e=N_E_REF, t=T_NOM, E=E_NOM, k_theta=None, m_p=MP_NOM):
    A, I = section_properties(B_DEFAULT, t)
    K, M = assemble(n_e, L_DEFAULT, E * I, RHO_DEFAULT * A)
    return apply_boundary_conditions(K, M, n_e,
                                     _k_inf(t, E) if k_theta is None else k_theta, m_p)


# =============================================================================
# Verification 1 — convergence en maillage
# =============================================================================
class TestConvergenceMaillage:
    """La convergence se teste SANS masse de bout.

    Au point nominal, la masse de bout porte 84 % de la masse modale du premier mode :
    la structure est pour l'essentiel une masse sur un ressort, et deux elements suffisent
    deja a 10 ppm. Un test de convergence mene la-bas ne solliciterait pas le maillage.
    """

    MAILLAGES = (2, 5, 10, 20, 50)

    def test_erreur_decroissante(self):
        exact = f1_cantilever_analytic(T_NOM, E_NOM)
        err = [abs(f1(_k_inf(), T_NOM, E_NOM, 0.0, n_e=n) - exact) / exact
               for n in self.MAILLAGES]
        assert all(b < a for a, b in zip(err, err[1:])), f"erreurs non decroissantes : {err}"

    def test_stabilisation_a_20_elements(self):
        """Critere de choix de n_e = 20 : passer a 50 ne change plus rien d'utile."""
        a = f1(_k_inf(), T_NOM, E_NOM, MP_NOM, n_e=20)
        b = f1(_k_inf(), T_NOM, E_NOM, MP_NOM, n_e=50)
        assert abs(b - a) / a < 1e-5

    def test_ordre_de_convergence_proche_de_quatre(self):
        """Element d'Hermite cubique : l'erreur sur la frequence doit etre en O(h^4)."""
        exact = f1_cantilever_analytic(T_NOM, E_NOM)
        err = [abs(f1(_k_inf(), T_NOM, E_NOM, 0.0, n_e=n) - exact) / exact
               for n in (4, 8, 16)]
        ordres = [np.log2(a / b) for a, b in zip(err, err[1:])]
        assert all(3.5 < p < 4.5 for p in ordres), f"ordres observes : {ordres}"


# =============================================================================
# Verification 2 — solution analytique de la console
# =============================================================================
class TestSolutionAnalytique:

    def test_ecart_inferieur_a_0_1_pourcent(self):
        """Critere de la spec : ecart < 0,1 % a 20 elements."""
        num = f1(_k_inf(), T_NOM, E_NOM, 0.0, n_e=N_E_REF)
        ana = f1_cantilever_analytic(T_NOM, E_NOM)
        assert abs(num - ana) / ana < 1e-3

    def test_non_regression_serree(self):
        """Le critere de la spec laisse passer une masse localisee (-0,115 %). Pas celui-ci."""
        num = f1(_k_inf(), T_NOM, E_NOM, 0.0, n_e=N_E_REF)
        ana = f1_cantilever_analytic(T_NOM, E_NOM)
        assert abs(num - ana) / ana < 1e-5

    @pytest.mark.parametrize("kappa", [1e6, 1e7, 1e8, 1e9])
    def test_insensible_au_choix_de_kappa_infini(self, kappa):
        """Le resultat ne doit pas dependre de la valeur choisie pour emuler l'infini."""
        kt = k_theta_from_kappa(kappa, T_NOM, E_NOM)
        ana = f1_cantilever_analytic(T_NOM, E_NOM)
        assert abs(f1(kt, T_NOM, E_NOM, 0.0, n_e=N_E_REF) - ana) / ana < 1e-4

    def test_mise_a_l_echelle_en_racine_de_E(self):
        """A geometrie fixee, f_1 doit varier comme la racine du module d'Young."""
        r = f1(_k_inf(T_NOM, 4 * E_NOM), T_NOM, 4 * E_NOM, 0.0) / \
            f1(_k_inf(T_NOM, E_NOM), T_NOM, E_NOM, 0.0)
        assert abs(r - 2.0) < 1e-6


# =============================================================================
# Verification 3 — limite basse de raideur de liaison
# =============================================================================
class TestLimiteBasse:

    def test_mode_de_corps_rigide(self):
        """k_theta -> 0 : la poutre tourne autour de l'appui sans se deformer, donc f = 0."""
        f = frequencies(1e-9, T_NOM, E_NOM, 0.0, n_e=N_E_REF, n_modes=2)
        assert f[0] < 1e-6, f"mode de corps rigide attendu a 0 Hz, obtenu {f[0]}"

    def test_premier_mode_elastique_appui_libre(self):
        """Le premier mode ELASTIQUE passe de beta_1 L = 1,8751 a 3,9266."""
        f = frequencies(1e-9, T_NOM, E_NOM, 0.0, n_e=N_E_REF, n_modes=2)
        ana = f1_pinned_free_analytic(T_NOM, E_NOM)
        assert abs(f[1] - ana) / ana < 1e-3

    def test_asymptote_de_rotation(self):
        """A raideur faible, omega^2 = k_theta / J avec J l'inertie autour de l'appui."""
        A, _ = section_properties(B_DEFAULT, T_NOM)
        rhoA = RHO_DEFAULT * A
        J = rhoA * L_DEFAULT ** 3 / 3 + MP_NOM * L_DEFAULT ** 2
        kt = 1e-2
        attendu = np.sqrt(kt / J) / (2 * np.pi)
        assert abs(f1(kt, T_NOM, E_NOM, MP_NOM) - attendu) / attendu < 1e-3

    def test_les_deux_constantes_sont_racines_de_leurs_equations(self):
        """Controle des constantes elles-memes, independamment du simulateur."""
        b = BETA_L_CANTILEVER
        assert abs(np.cos(b) * np.cosh(b) + 1.0) < 1e-10
        b = BETA_L_PINNED_FREE
        assert abs(np.tan(b) - np.tanh(b)) < 1e-9


# =============================================================================
# Garde-fous structurels
# =============================================================================
class TestProprietesStructurelles:

    @pytest.mark.parametrize("n_e", [1, 2, 5, 20])
    def test_dimensions(self, n_e):
        A, I = section_properties(B_DEFAULT, T_NOM)
        K, M = assemble(n_e, L_DEFAULT, E_NOM * I, RHO_DEFAULT * A)
        assert K.shape == M.shape == (2 * (n_e + 1), 2 * (n_e + 1))
        Kc, Mc = apply_boundary_conditions(K, M, n_e, 1.0, MP_NOM)
        assert Kc.shape == Mc.shape == (2 * n_e + 1, 2 * n_e + 1)

    def test_proprietes_de_section_valeurs_absolues(self):
        """Ancrage externe, et non comparaison du code avec lui-meme.

        Sans ce test, une erreur sur I (b t^3 / 6 au lieu de b t^3 / 12) passe TOUTE la
        suite : la reference analytique appelle la meme fonction que le simulateur, donc
        les deux se trompent ensemble et s'accordent. Les deux valeurs ci-dessous sont
        calculees a la main : A = 0,030 x 0,003 ; I = 0,030 x 0,003^3 / 12.
        """
        A, I = section_properties(0.030, 0.003)
        assert abs(A - 9.0e-5) < 1e-18
        assert abs(I - 6.75e-11) < 1e-24

    def test_valeur_de_reference_du_point_nominal(self):
        """Non-regression absolue. A ne modifier qu'en sachant pourquoi."""
        assert abs(f1(10 ** 2.5, T_NOM, E_NOM, MP_NOM, n_e=20) - 9.938923424) < 1e-6

    def test_symetrie_apres_conditions_aux_limites(self):
        Kc, Mc = _matrices()
        assert np.allclose(Kc, Kc.T, rtol=0, atol=0)
        assert np.allclose(Mc, Mc.T, rtol=0, atol=0)

    def test_M_definie_positive(self):
        """C'est la propriete qui autorise Cholesky, donc eigh. Sans elle, rien ne tourne."""
        _, Mc = _matrices()
        assert np.linalg.eigvalsh(Mc).min() > 0

    def test_K_semi_definie_positive(self):
        Kc, _ = _matrices(k_theta=0.0)
        assert np.linalg.eigvalsh(Kc).min() > -1e-6 * np.linalg.norm(Kc)

    def test_modes_M_orthogonaux(self):
        Kc, Mc = _matrices()
        _, V = eigh(Kc, Mc)
        assert np.max(np.abs(V.T @ Mc @ V - np.eye(Kc.shape[0]))) < 1e-10

    def test_noyau_de_la_raideur_elementaire(self):
        """Un element libre ne resiste pas aux deux mouvements de corps rigide."""
        from beam_fem import element_stiffness
        Ke = element_stiffness(1.0, 1.0)
        assert np.linalg.matrix_rank(Ke, tol=1e-10) == 2

    def test_masse_elementaire_conserve_la_masse(self):
        from beam_fem import element_mass
        Me = element_mass(2.0, 3.0)
        assert abs(Me[0, 0] + Me[2, 2] + 2 * Me[0, 2] - 2.0 * 3.0) < 1e-12


class TestComportementPhysique:

    def test_f1_strictement_positive_sur_le_domaine(self):
        rng = np.random.default_rng(0)
        U = rng.uniform(-1, 1, size=(200, 4))
        from beam_fem import f1_batch
        P = np.column_stack([10 ** (2.5 + 2.5 * U[:, 0]), (3.0 + U[:, 1]) * 1e-3,
                             (71.0 + 3.0 * U[:, 2]) * 1e9, 0.10 + 0.10 * U[:, 3]])
        F = f1_batch(P)
        assert F.shape == (200,)
        assert np.all(F > 0)

    @pytest.mark.parametrize("t,E,m_p", [(2e-3, 68e9, 0.0), (3e-3, 71e9, 0.10), (4e-3, 74e9, 0.20)])
    def test_f1_croissante_en_k_theta(self, t, E, m_p):
        """Serrer la liaison ne peut pas faire baisser la frequence."""
        g = np.array([f1(10 ** x, t, E, m_p) for x in np.linspace(0, 5, 25)])
        assert np.all(np.diff(g) > 0)

    def test_f1_decroissante_en_masse_de_bout(self):
        """Ajouter de la masse sans toucher a la raideur fait baisser la frequence."""
        g = [f1(10 ** 2.5, T_NOM, E_NOM, m) for m in (0.0, 0.05, 0.10, 0.20)]
        assert all(b < a for a, b in zip(g, g[1:]))

    def test_invariance_adimensionnelle(self):
        """f_1 est invariante le long de (1, 1, -2, 1) en coordonnees logarithmiques."""
        base = f1(10 ** 2.5, T_NOM, E_NOM, MP_NOM)
        for s in (0.9, 1.1, 1.3):
            v = f1(s * 10 ** 2.5, s * T_NOM, E_NOM / s ** 2, s * MP_NOM)
            assert abs(v - base) / base < 1e-8
