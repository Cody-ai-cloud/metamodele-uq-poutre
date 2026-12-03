"""Porte du 1er decembre, critere 2 : le jeu de donnees complet est genere,
sur disque, et CONFORME A CE QU'IL ANNONCE.

C'est le fichier qui manquait. Sans lui, rien ne verifie que la variable qui
porte toute la these du dossier — la distance au domaine d'apprentissage — est
bien celle que les metadonnees pretendent. L'assertion test_d_dans_sa_coquille
est celle qui aurait attrape le bug de projection en trois lignes.
"""
import numpy as np
import pytest

import doe
from doe import (CENTRE, DEMI, RAYONS, COQ, D, U_MIN,
                 lhs, distance, admissible, vers_physique, vers_normalise, construire)

N_TEST = 200
TAILLES = (50, 100, 200, 400)
GRAINES = (0, 1, 2)


@pytest.fixture(scope="module")
def plan():
    jeux, meta = construire(tailles=TAILLES, graines=GRAINES, n_test=N_TEST)
    return jeux, meta


# ------------------------------------------------------------- les effectifs
def test_effectifs_et_total(plan):
    jeux, meta = plan
    for N in TAILLES:
        for s in GRAINES:
            assert jeux[f"train_N{N}_g{s}"].shape == (N, D)
    for nm in COQ:
        assert jeux[f"test_{nm}"].shape == (N_TEST, D)
    attendu = sum(TAILLES) * len(GRAINES) + len(COQ) * N_TEST
    assert meta["n_total"] == attendu == 3050


def test_douze_jeux_d_apprentissage(plan):
    jeux, _ = plan
    noms = [k for k in jeux if k.startswith("train_")]
    assert len(noms) == 12, "il faut 4 tailles x 3 graines"
    assert len(set(noms)) == 12


# --------------------------------- la variable controlee : d dans sa coquille
def test_d_dans_sa_coquille(plan):
    """L'assertion centrale du lot. Elle echoue si un point a ete projete APRES
    avoir ete classe : la projection deplace d pour un point sur huit."""
    jeux, _ = plan
    for k, nm in enumerate(COQ):
        d = distance(jeux[f"test_{nm}"])
        a, b = RAYONS[k], RAYONS[k + 1]
        assert (d > a).all(), f"{nm} : {int((d <= a).sum())} point(s) sous la borne basse {a}"
        assert (d <= b).all(), f"{nm} : {int((d > b).sum())} point(s) au-dela de {b}"


def test_coquilles_disjointes(plan):
    jeux, _ = plan
    bornes = [(RAYONS[k], RAYONS[k + 1]) for k in range(len(COQ))]
    for i in range(len(bornes) - 1):
        assert bornes[i][1] == bornes[i + 1][0], "les coquilles doivent etre contigues et disjointes"
    dmax = [distance(jeux[f"test_{nm}"]).max() for nm in COQ]
    dmin = [distance(jeux[f"test_{nm}"]).min() for nm in COQ]
    for i in range(len(COQ) - 1):
        assert dmax[i] <= dmin[i + 1], "recouvrement entre deux coquilles"


def test_d_coherente_avec_les_coordonnees(plan):
    """La colonne d stockee doit etre recalculable depuis les points, a l'identique."""
    jeux, _ = plan
    for nm in COQ:
        U = jeux[f"test_{nm}"]
        assert np.array_equal(distance(U), np.max(np.abs(U), axis=1))


def test_apprentissage_dans_le_domaine_nominal(plan):
    jeux, _ = plan
    for N in TAILLES:
        for s in GRAINES:
            d = distance(jeux[f"train_N{N}_g{s}"])
            assert d.max() <= 1.0 + 1e-12, "un point d'apprentissage sort de D_0"


# ----------------------------------------------- l'admissibilite physique
def test_tous_les_points_admissibles(plan):
    jeux, _ = plan
    for nom, U in jeux.items():
        assert admissible(U).all(), f"{nom} : point(s) non admissible(s)"
        P = vers_physique(U)
        assert (P[:, 3] >= -1e-12).all(), f"{nom} : masse de bout negative"
        assert (P[:, 1] >= 1.0 - 1e-12).all(), f"{nom} : epaisseur sous 1 mm"
        assert (P[:, 2] > 0).all(), f"{nom} : module d'Young negatif"


def test_aucun_point_sature_signature_du_rejet(plan):
    """Signature du rejet : AUCUN point pose exactement sur la face m_p = 0.
    Si ce test echoue, c'est que le code projette au lieu de rejeter."""
    jeux, _ = plan
    for nm in COQ:
        U = jeux[f"test_{nm}"]
        colles = int(np.sum(np.isclose(U[:, 3], U_MIN[3])))
        assert colles == 0, f"{nm} : {colles} point(s) colle(s) sur m_p = 0 — projection detectee"


def test_taux_de_rejet_rapporte_et_plausible(plan):
    """Le taux de rejet doit etre dans les metadonnees (il va dans le rapport)
    et valoir environ 1/4 : u_4 dans [-2;-1] est un quart de [-2;2]."""
    _, meta = plan
    for info in meta["test"]:
        assert "taux_rejet_admissibilite" in info
        assert 0.20 < info["taux_rejet_admissibilite"] < 0.30, info


# ------------------------------------------------------ l'hypercube latin
def test_stratification_de_chaque_jeu(plan):
    """Un point par strate sur chaque axe, pour les douze jeux. C'est la seule
    propriete que le LHS garantit, donc la seule qu'on puisse tester."""
    jeux, _ = plan
    for N in TAILLES:
        for s in GRAINES:
            U = jeux[f"train_N{N}_g{s}"]
            for j in range(D):
                strates = np.clip(np.floor((U[:, j] + 1) / 2 * N).astype(int), 0, N - 1)
                assert len(np.unique(strates)) == N, \
                    f"train_N{N}_g{s}, axe {j+1} : {N - len(np.unique(strates))} strate(s) vide(s)"


def test_graines_distinctes_donnent_des_jeux_distincts(plan):
    jeux, _ = plan
    for N in TAILLES:
        a, b = jeux[f"train_N{N}_g0"], jeux[f"train_N{N}_g1"]
        assert not np.allclose(a, b), f"les graines 0 et 1 donnent le meme jeu a N={N}"


# ----------------------------------------------------- la reproductibilite
def test_reproductibilite_bit_a_bit():
    """Toute graine doit etre un entier litteral. Une graine derivee de hash()
    d'une chaine est salee par processus : le plan change a chaque execution."""
    j1, _ = construire(tailles=(50,), graines=(0,), n_test=50)
    j2, _ = construire(tailles=(50,), graines=(0,), n_test=50)
    for k in j1:
        assert np.array_equal(j1[k], j2[k]), f"{k} n'est pas reproductible"


def test_pas_de_hash_dans_le_module():
    """Garde-fou de relecture : aucun APPEL a hash() dans doe.py.

    Analyse de l'arbre syntaxique et non du texte : une recherche textuelle
    mordrait sur le mot hash() ecrit dans un commentaire ou une docstring, ce
    qui est exactement ce qui est arrive la premiere fois.
    """
    import ast, inspect
    arbre = ast.parse(inspect.getsource(doe))
    appels = [n for n in ast.walk(arbre)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "hash"]
    assert not appels, f"appel a hash() ligne(s) {[n.lineno for n in appels]}"


# -------------------------------------------------- la normalisation
def test_aller_retour_normalisation():
    U = lhs(300, graine=99)
    assert np.max(np.abs(vers_normalise(vers_physique(U)) - U)) < 1e-12


def test_bornes_physiques_du_domaine_nominal():
    lo, hi = vers_physique(-np.ones(D)), vers_physique(np.ones(D))
    assert np.allclose(lo, [0.0, 2.0, 68.0, 0.0])
    assert np.allclose(hi, [5.0, 4.0, 74.0, 0.20])


def test_seuls_les_seuils_attendus_sont_actifs():
    """Seule m_p >= 0 coupe le domaine pour lambda <= 2 : t >= 1 mm est saturee
    exactement au coin, E > 0 est hors d'atteinte d'un facteur 12."""
    assert U_MIN[3] == pytest.approx(-1.0)
    assert U_MIN[1] == pytest.approx(-2.0)
    assert U_MIN[2] < -20.0
    assert not np.isfinite(U_MIN[0])
