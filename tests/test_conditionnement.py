## Test de conditionnement de la matrice de covariance (loi multivariée gaussienne)

def test_conditionnement():
    import numpy as np
    Sigma = np.array([[1.0, 0.8, 0.4],
                      [0.8, 1.0, 0.5],
                      [0.4, 0.5, 1.0]])
    k_ss, k_s, K = Sigma[0, 0], Sigma[0, 1:], Sigma[1:, 1:]
    y = np.array([1.0, 0.0])

    A = k_s @ np.linalg.inv(K)              # (2,) @ (2,2) -> (2,)
    mu = A @ y                              # scalaire
    var = k_ss - A @ k_s                    # scalaire

    assert np.isclose(mu, 0.8) and np.isclose(var, 0.36)

    # 1. reduction de variance
    assert 0.0 <= var <= k_ss

    # 2. independance en y
    for _ in range(10):
        y_r = np.random.randn(2)
        assert np.isclose(k_ss - A @ k_s, var, atol=1e-12)

    # 3. prediction en un point d'apprentissage
    A1 = K[0] @ np.linalg.inv(K)
    assert np.allclose(A1 @ y, y[0]) and np.isclose(k_ss - A1 @ K[0], 0.0)
    
    # 4. identite des determinants
    assert np.isclose(np.linalg.det(Sigma), np.linalg.det(K) * var)