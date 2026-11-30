"""
tests/test_doe.py — Plan d'experience (lot L6).

Ce que ces tests protegent : la variable controlee du projet est d(u) = ||u||_inf.
Si elle n'est pas exactement ce que les metadonnees annoncent, la figure 1 du
rapport ne veut plus rien dire. Les tests ci-dessous verifient donc d'abord la
geometrie du plan, et seulement ensuite les comptages.
"""
import json

import numpy as np
import pytest

from doe import (
    CENTRES, COQUILLES, DEMI_LARGEURS, GRAINES, N_TEST_PAR_COQUILLE, TAILLES,
    U_MIN, charger, coquille, distance, generer, hypercube_latin,
    physique_vers_u, projeter, u_vers_physique,
)


@pytest.fixture(scope="module")
def jeux(tmp_path_factory):
    """Une seule generation pour tout le module : elle coute une seconde."""
    d = tmp_path_factory.mktemp("data")
    meta = generer(dossier=d, mode="projection", verbeux=False)
    train, test, meta_relue = charger(d)
    return train, test, meta_relue, meta


# =============================================================================
# Changement de variables
# =============================================================================
class TestCoordonnees:

    def test_aller_retour_exact(self):
        rng = np.random.default_rng(0)
        U = rng.uniform(-2, 2, size=(500, 4))
        assert np.max(np.abs(physique_vers_u(u_vers_physique(U)) - U)) < 1e-12

    def test_le_centre_du_domaine_est_le_point_nominal(self):
        P = u_vers_physique(np.zeros((1, 4)))[0]
        assert abs(P[0] - 10 ** 2.5) < 1e-9      # k_theta
        assert abs(P[1] - 3.0e-3) < 1e-15        # t
        assert abs(P[2] - 71.0e9) < 1e-3         # E
        assert abs(P[3] - 0.10) < 1e-15          # m_p

    def test_les_coins_du_domaine_nominal(self):
        P = u_vers_physique(np.array([[-1, -1, -1, -1], [1, 1, 1, 1]]))
        assert abs(P[0, 0] - 1.0) < 1e-9 and abs(P[1, 0] - 1e5) < 1e-6
        assert abs(P[0, 1] - 2e-3) < 1e-15 and abs(P[1, 1] - 4e-3) < 1e-15
        assert abs(P[0, 3] - 0.0) < 1e-15 and abs(P[1, 3] - 0.20) < 1e-15

    def test_distance_est_la_norme_infinie(self):
        U = np.array([[0.3, -0.9, 0.1, 0.2], [1.4, 0.0, -0.2, 0.0]])
        assert np.allclose(distance(U), [0.9, 1.4])


# =============================================================================
# Hypercube latin
# =============================================================================
class TestHypercubeLatin:

    @pytest.mark.parametrize("N", [50, 100, 200, 400])
    def test_stratification_une_tranche_un_point(self, N):
        """La propriete qui distingue un LHS d'un tirage uniforme independant :
        chaque axe decoupe en N tranches egales recoit exactement un point par tranche."""
        U = hypercube_latin(N, graine=0)
        for j in range(4):
            tranches = np.floor((U[:, j] + 1) / 2 * N).astype(int)
            assert sorted(tranches) == list(range(N)), f"axe {j} mal stratifie"

    def test_reste_dans_le_domaine_nominal(self):
        U = hypercube_latin(200, graine=3)
        assert distance(U).max() <= 1.0

    def test_reproductible(self):
        assert np.array_equal(hypercube_latin(50, 7), hypercube_latin(50, 7))

    def test_graines_differentes_donnent_des_jeux_differents(self):
        assert not np.allclose(hypercube_latin(50, 0), hypercube_latin(50, 1))


# =============================================================================
# Coquilles de test
# =============================================================================
class TestCoquilles:

    @pytest.mark.parametrize("nom", list(COQUILLES))
    def test_bornes_respectees_au_tirage(self, nom):
        a, b = COQUILLES[nom]
        d = distance(coquille(300, a, b, graine=11))
        assert np.all(d > a) and np.all(d <= b)

    def test_coquilles_disjointes(self):
        bornes = list(COQUILLES.values())
        for (a1, b1), (a2, b2) in zip(bornes, bornes[1:]):
            assert b1 == a2, "les coquilles doivent etre jointives et disjointes"

    def test_mode_rejet_donne_des_points_tous_admissibles(self):
        a, b = COQUILLES["S3"]
        U = coquille(300, a, b, graine=5, admissible_seulement=True)
        assert np.all(U >= U_MIN)
        d = distance(U)
        assert np.all(d > a) and np.all(d <= b), "d doit rester exacte en mode rejet"

    def test_mode_projection_deplace_des_points_et_le_dit(self):
        """En mode projection, d(u) n'est plus exacte. Le test ne l'interdit pas :
        il exige que ce soit mesure et consigne."""
        a, b = COQUILLES["S3"]
        U = coquille(300, a, b, graine=5)
        Up, modifie = projeter(U)
        assert modifie.any(), "a d = 2, des points doivent etre non physiques"
        assert np.any(distance(Up) <= a), "certains sortent de leur coquille"


# =============================================================================
# Admissibilite physique
# =============================================================================
class TestAdmissibilite:

    def test_tous_les_points_livres_sont_physiques(self, jeux):
        train, test, _, _ = jeux
        for jeu in (train, test):
            assert np.all(jeu["m_p"] >= 0.0), "masse negative livree"
            assert np.all(jeu["t"] >= 1e-3 - 1e-15), "epaisseur sous 1 mm livree"
            assert np.all(jeu["E"] > 0.0)
            assert np.all(jeu["k_theta"] > 0.0)

    def test_la_projection_ramene_sur_le_bord_et_pas_ailleurs(self):
        U = np.array([[0.0, 0.0, 0.0, -1.7], [0.0, -3.0, 0.0, 0.5]])
        Up, modifie = projeter(U)
        assert np.all(modifie)
        assert Up[0, 3] == -1.0 and Up[1, 1] == -2.0
        assert Up[0, 0] == 0.0, "les autres composantes ne doivent pas bouger"


# =============================================================================
# Comptages, metadonnees, rechargement
# =============================================================================
class TestJeuxLivres:

    def test_comptages(self, jeux):
        train, test, meta, _ = jeux
        assert len(train["f1"]) == sum(TAILLES) * len(GRAINES) == 2250
        assert len(test["f1"]) == len(COQUILLES) * N_TEST_PAR_COQUILLE == 800
        assert meta["n_total"] == 3050

    def test_douze_jeux_d_apprentissage(self, jeux):
        train, _, _, _ = jeux
        jeux_vus = sorted(set(train["jeu"]))
        assert len(jeux_vus) == 12
        for N in TAILLES:
            assert sum(train["N"] == N) == N * len(GRAINES)

    def test_deux_cents_points_par_coquille(self, jeux):
        _, test, _, _ = jeux
        for nom in COQUILLES:
            assert sum(test["coquille"] == nom) == N_TEST_PAR_COQUILLE

    def test_metadonnees_rapportent_le_taux_de_projection(self, jeux):
        _, _, meta, _ = jeux
        for c in meta["test"]:
            for cle in ("taux_projection", "sortis_de_coquille",
                        "part_inadmissible_de_la_coquille", "d_moyen"):
                assert cle in c, f"metadonnee manquante : {cle}"
        s0 = next(c for c in meta["test"] if c["coquille"] == "S0")
        assert s0["taux_projection"] == 0.0, "D_0 est entierement admissible"

    def test_la_distance_stockee_correspond_aux_coordonnees(self, jeux):
        _, test, _, _ = jeux
        U = np.column_stack([test[f"u{j}"] for j in (1, 2, 3, 4)])
        assert np.max(np.abs(distance(U) - test["d_retenu"])) < 1e-9

    def test_reponses_strictement_positives(self, jeux):
        train, test, _, _ = jeux
        assert np.all(train["f1"] > 0) and np.all(test["f1"] > 0)

    def test_apprentissage_entierement_dans_le_domaine_nominal(self, jeux):
        train, _, _, _ = jeux
        U = np.column_stack([train[f"u{j}"] for j in (1, 2, 3, 4)])
        assert distance(U).max() <= 1.0 + 1e-12

    def test_rechargement_en_une_ligne(self, tmp_path):
        generer(dossier=tmp_path, verbeux=False)
        train, test, meta = charger(tmp_path)
        assert len(train["f1"]) == 2250 and len(test["f1"]) == 800
        assert meta["mode"] == "projection"

    def test_generation_reproductible(self, tmp_path):
        a = generer(dossier=tmp_path / "a", verbeux=False)
        b = generer(dossier=tmp_path / "b", verbeux=False)
        ta, _, _ = charger(tmp_path / "a")
        tb, _, _ = charger(tmp_path / "b")
        assert np.array_equal(ta["f1"], tb["f1"])
        assert a["test"][3]["taux_projection"] == b["test"][3]["taux_projection"]
