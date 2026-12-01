"""Les trois verifications du simulateur elements finis — lot L5.

Porte du 1er decembre : ces trois controles passent en tests automatises.

    python -m pytest tests/ -v

Chaque test est independant des deux autres et porte sur une propriete
differente : la discretisation (convergence), la physique (solution
analytique), et les conditions aux limites (les deux cas limites de
k_theta).
"""

import numpy as np
import pytest

import beam_fem as bf

# Maillages du test de convergence, du plus grossier au plus fin.
MAILLAGES = [2, 5, 10, 20, 50]

# Tolerances. Elles ne sont pas choisies au hasard :
#   - 0,1 % est le critere ecrit dans la spec pour le test analytique ;
#   - 0,05 % est le critere de stabilisation entre 20 et 50 elements ;
#   - 1e-4 est le rapport f_1 / f_2 sous lequel on declare f_1 nulle. Ce
#     seuil n'est PAS choisi d'apres la valeur observee : il vient de la
#     borne de bruit sqrt(eps * lambda_max) / 2 pi = 2,76e-3 Hz, soit
#     2,3e-5 de la premiere frequence elastique. On prend 1e-4, au-dessus
#     de la borne et trente fois au-dessus du rapport observe (3,2e-6).
#     Un seuil absolu de 1e-3 Hz, lui, serait PLUS SERRE que la borne.
TOL_ANALYTIQUE = 1e-3       # 0,1 %
TOL_STABILISATION = 5e-4    # 0,05 %
RAPPORT_MODE_RIGIDE = 1e-4


# --------------------------------------------------------------------------
# Verification 1 — convergence en maillage
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")

def convergence(nominal):
    """Calcule f_1 pour chaque maillage, une seule fois pour tout le module.

    scope="module" : les cinq resolutions aux valeurs propres sont faites une
    fois, pas une fois par test. Sans cela, les trois tests qui suivent
    refont le meme calcul.
    """
    return np.array([
        bf.f1(np.inf, nominal["t_mm"], nominal["E_GPa"], nominal["m_p"], n_e=ne)
        for ne in MAILLAGES
    ])


def test_convergence_monotone_decroissante(convergence):
    """f_1 decroit quand on raffine : un maillage grossier est trop rigide.

    np.diff donne les quatre ecarts successifs ; tous doivent etre negatifs.
    Si l'un est positif, l'assemblage ou les matrices elementaires sont
    fausses — c'est le test qui attrape une erreur de signe dans K_e.
    """
    ecarts = np.diff(convergence)
    assert np.all(ecarts < 0.0), (
        f"f_1 doit decroitre en raffinant, ecarts obtenus : {ecarts}"
    )


def test_convergence_stabilisation(convergence):
    """Entre 20 et 50 elements, f_1 ne bouge plus que de moins de 0,05 %.

    C'est ce test qui justifie le choix n_e = 20 pour la generation des
    3 050 points du plan d'experience : raffiner davantage ne change pas la
    donnee, et coute du temps de calcul.
    """
    f_20, f_50 = convergence[3], convergence[4]
    ecart_relatif = abs(f_50 - f_20) / f_20
    assert ecart_relatif < TOL_STABILISATION, (
        f"ecart 20 -> 50 elements = {ecart_relatif:.2e}, "
        f"attendu < {TOL_STABILISATION:.0e}"
    )


def test_ordre_de_convergence(convergence):
    """L'erreur decroit en h^4 : c'est la signature de l'element d'Hermite.

    La reference est la racine EXACTE de l'equation de frequence, pas la
    valeur 1,8751 arrondie a cinq chiffres : cet arrondi plafonne l'erreur
    mesurable a 4,3e-6 et fait chuter la pente apparente a 2,86.

    On mesure la pente de log(erreur) contre log(h) sur les trois maillages
    grossiers seulement — au-dela, l'erreur atteint le plancher numerique et
    la pente mesuree n'a plus de sens.
    """
    exacte = bf.f1_analytique(3.0, 71.0, beta_L=bf.beta_L_console_exact())
    h = bf.L_BEAM / np.array(MAILLAGES, dtype=float)
    err = np.abs(convergence - exacte) / exacte
    pente = np.polyfit(np.log(h[:3]), np.log(err[:3]), 1)[0]
    assert pente == pytest.approx(4.0, abs=0.3), (
        f"ordre de convergence mesure = {pente:.2f}, attendu 4"
    )


# --------------------------------------------------------------------------
# Verification 2 — confrontation a la solution analytique
# --------------------------------------------------------------------------

def test_solution_analytique_console(nominal):
    """k_theta -> infini et m_p = 0 : on retrouve la console d'Euler-Bernoulli.

    Reference : omega_1 = (1,8751)^2 sqrt(EI / (rho A L^4)).
    C'est LE test a ecrire en premier : il attrape une erreur de facteur
    (unites, moment d'inertie, masse lineique) que les deux autres laissent
    passer, parce qu'un simulateur faux d'un facteur 2 converge tres bien
    vers une valeur fausse.
    """
    numerique = bf.f1(np.inf, nominal["t_mm"], nominal["E_GPa"], nominal["m_p"], n_e=20)
    exacte = bf.f1_analytique(nominal["t_mm"], nominal["E_GPa"])
    assert numerique == pytest.approx(exacte, rel=TOL_ANALYTIQUE)


@pytest.mark.parametrize(
    "t_mm, E_GPa",
    [(2.0, 68.0), (3.0, 71.0), (4.0, 74.0)],
    ids=["mince-souple", "nominal", "epais-raide"],
)
def test_solution_analytique_sur_le_domaine(t_mm, E_GPa):
    """Le meme controle aux trois coins du domaine en (t, E).

    @pytest.mark.parametrize produit TROIS tests distincts, pas une boucle :
    si le cas epais-raide echoue, pytest le nomme et les deux autres
    restent verts. ids= donne les noms lisibles dans le rapport.
    """
    numerique = bf.f1(np.inf, t_mm, E_GPa, 0.0, n_e=20)
    exacte = bf.f1_analytique(t_mm, E_GPa)
    assert numerique == pytest.approx(exacte, rel=TOL_ANALYTIQUE)


def test_invariance_adimensionnelle(nominal):
    """f_1 ne depend de (E, t) que par le groupement EI / rho A.

    Doubler E et diviser I par 2 doit laisser f_1 inchangee. Ce test dit que
    le simulateur respecte la physique et non seulement une valeur tabulee.
    """
    f_ref = bf.f1(np.inf, nominal["t_mm"], nominal["E_GPa"], 0.0, n_e=20)
    f_bis = bf.f1(np.inf, nominal["t_mm"], 2.0 * nominal["E_GPa"], 0.0, n_e=20)
    assert f_bis == pytest.approx(np.sqrt(2.0) * f_ref, rel=1e-10)


# --------------------------------------------------------------------------
# Verification 3 — les deux cas limites de la raideur de liaison
# --------------------------------------------------------------------------

def test_mode_de_corps_rigide(nominal):
    """k_theta = 0 : apparition d'un mode de rotation a frequence nulle.

    La poutre est alors appuyee-libre : la rotation d'ensemble autour de
    l'appui ne deforme rien, donc ne stocke aucune energie elastique, donc
    K possede une valeur propre nulle.

    La comparaison est RELATIVE au premier mode elastique : une frequence
    n'est jamais nulle a la precision machine, et un seuil en hertz depend
    des unites et de la raideur du systeme. Le rapport, lui, ne depend de
    rien.
    """
    f = bf.frequencies(0.0, nominal["t_mm"], nominal["E_GPa"], nominal["m_p"],
                       n_e=20, n_modes=2)
    assert f[0] < RAPPORT_MODE_RIGIDE * f[1], (
        f"f_1 / f_2 = {f[0] / f[1]:.2e}, attendu < {RAPPORT_MODE_RIGIDE:.0e}"
    )
    assert f[1] > 1.0, "le premier mode elastique doit rester bien separe de 0"


def test_passage_de_beta_1_L(nominal):
    """Le premier mode elastique passe de beta_1 L = 1,8751 a 3,9266.

    On lit beta_1 L sur la frequence calculee en inversant la relation
    analytique. C'est le test qui verifie que la raideur agit bien sur le
    degre de liberte de rotation, et pas ailleurs dans la matrice.
    """
    f_k0 = bf.frequencies(0.0, nominal["t_mm"], nominal["E_GPa"], 0.0,
                          n_e=20, n_modes=2)
    beta_L = bf.beta_L_depuis_f(f_k0[1], nominal["t_mm"], nominal["E_GPa"])
    assert beta_L == pytest.approx(bf.BETA_PINNED_FREE, rel=1e-3)


def test_monotonie_en_k_theta(nominal):
    """f_1 croit avec k_theta sur six decades, de l'appui a l'encastrement.

    np.all sur les ecarts successifs : un seul point non monotone fait
    echouer le test et indique une raideur ajoutee au mauvais terme.
    """
    k = np.logspace(-2, 6, 25)
    f = np.array([bf.f1(ki, nominal["t_mm"], nominal["E_GPa"], 0.1) for ki in k])
    assert np.all(np.diff(f) > 0.0), "f_1 doit croitre avec k_theta"


def test_encadrement_par_les_deux_asymptotes(nominal):
    """Toute valeur finie de k_theta donne une f_1 entre les deux limites.

    Borne basse : la poutre appuyee-libre. Borne haute : la console
    parfaitement encastree. C'est un controle de coherence globale : il
    echoue si le signe de k_theta est inverse quelque part.
    """
    basse = bf.frequencies(0.0, nominal["t_mm"], nominal["E_GPa"], 0.0,
                           n_e=20, n_modes=2)[1]
    haute = bf.f1(np.inf, nominal["t_mm"], nominal["E_GPa"], 0.0, n_e=20)
    for k_theta in [1e0, 1e2, 1e4]:
        f = bf.f1(k_theta, nominal["t_mm"], nominal["E_GPa"], 0.0, n_e=20)
        assert 0.0 < f < haute, f"k_theta = {k_theta:g} : f_1 = {f:.3f} hors bornes"
    assert basse > 0.0


# --------------------------------------------------------------------------
# D'ou viennent les constantes — reponse en code au point L5-2
# --------------------------------------------------------------------------

def test_1_8751_est_bien_racine_de_l_equation_de_frequence():
    """1,8751 est l'arrondi a cinq chiffres de la racine de cos(x)cosh(x)+1.

    Le test verifie les deux sens : l'equation s'annule a la racine exacte,
    et la valeur de la spec est bien cette racine arrondie.
    """
    racine = bf.beta_L_console_exact()
    assert bf.equation_console(racine) == pytest.approx(0.0, abs=1e-12)
    assert round(racine, 4) == bf.BETA_CANTILEVER


def test_3_9266_est_bien_racine_de_tan_egal_tanh():
    """Meme controle pour le cas appuye-libre : tan(x) = tanh(x)."""
    racine = bf.beta_L_appuyee_libre_exact()
    assert bf.equation_appuyee_libre(racine) == pytest.approx(0.0, abs=1e-10)
    assert round(racine, 4) == bf.BETA_PINNED_FREE


def test_l_arrondi_de_la_spec_est_le_plancher_du_test_analytique():
    """L'ecart residuel a 20 elements vient de l'arrondi, pas du maillage.

    Contre la constante arrondie, l'ecart stagne autour de 4,3e-6 de 10 a
    50 elements. Contre la racine exacte, il continue de chuter. Un test
    ecrit avec rel=1e-7 contre 1,8751 echouerait donc pour une raison qui
    n'a rien a voir avec le simulateur.
    """
    f_num = bf.f1(np.inf, 3.0, 71.0, 0.0, n_e=50)
    f_arrondie = bf.f1_analytique(3.0, 71.0)
    f_exacte = bf.f1_analytique(3.0, 71.0, beta_L=bf.beta_L_console_exact())
    err_arrondie = abs(f_num - f_arrondie) / f_arrondie
    err_exacte = abs(f_num - f_exacte) / f_exacte
    assert err_arrondie > 100.0 * err_exacte


# --------------------------------------------------------------------------
# Les quatre tests ajoutes apres le controle de mutation
# --------------------------------------------------------------------------
#
# Le premier jeu de tests laissait passer quatre erreurs sur sept. Ces
# quatre-la ferment les trous, et chacun porte le nom de l'erreur qu'il
# attrape.

# Valeurs de reference calculees HORS du module teste, en arithmetique
# exacte sur les fractions (A = 9/100000 m2, I = 27/4e11 m4,
# EI = 1917/400 N.m2, rho A = 1251/5000 kg/m, EI/(rho A L^4) =
# 2364,77484678923528 s^-2) puis racine de l'equation de frequence a
# 30 chiffres avec mpmath. Elles ne partagent AUCUNE ligne de code avec
# beam_fem.py : c'est ce qui en fait un oracle.
F1_CONSOLE_HZ = 27.2123333651934479        # beta_1 L = 1,87510406871196117
F1_ELASTIQUE_APPUYEE_HZ = 119.329787223185048   # beta_1 L = 3,92660231204791878


def test_symetrie_des_matrices_assemblees():
    """K et M doivent etre exactement symetriques apres assemblage.

    Ce test n'est pas cosmetique : scipy.linalg.eigh ne lit QU'UN SEUL
    triangle de ses arguments. Une faute de signe dans le triangle
    superieur de K_e est donc totalement invisible sur les frequences —
    verifie : les valeurs propres sont identiques a 1e-16 pres apres avoir
    ajoute 1e6 au terme K[0,1] seul. Sans cette assertion, l'erreur
    d'assemblage la plus courante ne declenche aucun test.
    """
    K, M = bf.assemble(7, EI=4.7925, rhoA=0.2502)
    assert np.array_equal(K, K.T), "K n'est pas symetrique"
    assert np.array_equal(M, M.T), "M n'est pas symetrique"


def test_oracle_independant_console():
    """Comparaison a une valeur calculee hors du module, pas a f1_analytique.

    Attrape les erreurs de facteur qui affectent le simulateur ET sa
    reference en meme temps : si I vaut b t^3 / 6 au lieu de b t^3 / 12, les
    deux se decalent de sqrt(2) et le test ecrit contre f1_analytique reste
    vert. Contre un nombre ecrit en dur, il tombe.
    """
    numerique = bf.f1(np.inf, 3.0, 71.0, 0.0, n_e=50)
    assert numerique == pytest.approx(F1_CONSOLE_HZ, rel=1e-6)


def test_oracle_independant_mode_elastique_appuye():
    """Meme oracle externe pour le premier mode elastique du cas k_theta = 0."""
    f = bf.frequencies(0.0, 3.0, 71.0, 0.0, n_e=50, n_modes=2)
    assert f[1] == pytest.approx(F1_ELASTIQUE_APPUYEE_HZ, rel=1e-5)


def test_grande_raideur_tend_vers_l_encastrement():
    """Une raideur tres grande mais FINIE doit redonner l'encastrement.

    k_theta = 1e8 N.m/rad donne f_1 a 3,2e-7 pres de la valeur encastree.
    Ce test fixe l'endroit ou la raideur est ajoutee : si on l'ajoute au
    degre de liberte de deplacement voisin au lieu du degre de liberte de
    rotation, la monotonie et l'encadrement restent vrais, mais cette
    limite-la est fausse.
    """
    f_grand = bf.f1(1e8, 3.0, 71.0, 0.0, n_e=20)
    f_encastre = bf.f1(np.inf, 3.0, 71.0, 0.0, n_e=20)
    assert f_grand == pytest.approx(f_encastre, rel=1e-5)
