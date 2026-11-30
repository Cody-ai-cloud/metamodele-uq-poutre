"""Controles du conditionnement gaussien -- lot L1, point L1-1.

Lancer :  pytest tests/test_conditionnement.py -v
ou        python tests/test_conditionnement.py
"""
import numpy as np


def predict(Sigma, y):
    """Conditionnement d'une gaussienne jointe centree (moyenne nulle).

    Sigma : (1+N, 1+N) -- l'inconnue en premier, les N observations ensuite.
    y     : (N,)       -- les valeurs observees.
    Retourne (mu, var), les deux scalaires de la loi conditionnelle.
    """
    k_ss = Sigma[0, 0]            # scalaire
    k_s = Sigma[0, 1:]            # (N,)
    K = Sigma[1:, 1:]             # (N, N)
    A = k_s @ np.linalg.inv(K)    # (N,) @ (N,N) -> (N,)
    mu = A @ y                    # scalaire
    var = k_ss - A @ k_s          # scalaire : aucun y ici, c'est le point L1-3
    return mu, var


SIGMA = np.array([[1.0, 0.8, 0.4],
                  [0.8, 1.0, 0.5],
                  [0.4, 0.5, 1.0]])
Y = np.array([1.0, 0.0])


def test_valeurs_de_reference():
    mu, var = predict(SIGMA, Y)
    assert np.isclose(mu, 0.8)
    assert np.isclose(var, 0.36)


def test_reduction_de_variance():
    _, var = predict(SIGMA, Y)
    assert 0.0 <= var <= SIGMA[0, 0]


def test_variance_independante_de_y():
    _, var_ref = predict(SIGMA, Y)
    rng = np.random.default_rng(0)
    for _ in range(10):
        y_alea = rng.standard_normal(2)
        _, var = predict(SIGMA, y_alea)       # tout est recalcule avec un autre y
        assert np.isclose(var, var_ref, rtol=0, atol=1e-12)
    mu_dix, _ = predict(SIGMA, np.array([10.0, -3.0]))
    assert np.isclose(mu_dix, 8.0)            # la moyenne, elle, doit bouger


def test_prediction_en_un_point_d_apprentissage():
    # On remplace le point de test par le 1er point d'apprentissage :
    # k_s devient la 1re colonne de K, et k_ss devient K[0, 0].
    K = SIGMA[1:, 1:]
    Sigma_bis = np.block([[K[0, 0], K[0]],
                          [K[:, [0]], K]])
    mu, var = predict(Sigma_bis, Y)
    assert np.isclose(mu, Y[0])               # il restitue la valeur observee
    assert np.isclose(var, 0.0)               # sans bruit, il interpole exactement


def test_identite_des_determinants():
    _, var = predict(SIGMA, Y)
    K = SIGMA[1:, 1:]
    assert np.isclose(np.linalg.det(SIGMA), np.linalg.det(K) * var)


if __name__ == "__main__":
    for nom, fonction in sorted(globals().items()):
        if nom.startswith("test_"):
            fonction()
            print("OK", nom)
    print("\nLes 5 controles passent.")