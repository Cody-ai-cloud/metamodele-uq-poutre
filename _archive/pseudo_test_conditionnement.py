import numpy as np
rng = np.random.default_rng(0)
B = rng.standard_normal((3, 3))
def A(p): return B.T @ B + np.eye(3) + p * np.array([[0,1,0],[1,0,1],[0,1,0]])
dA = np.array([[0,1,0],[1,0,1],[0,1,0]], float)
p, h = 0.3, 1e-5
num = (np.linalg.inv(A(p+h)) - np.linalg.inv(A(p-h))) / (2*h)
ana = -np.linalg.inv(A(p)) @ dA @ np.linalg.inv(A(p))
print('erreur relative :', np.abs(num-ana).max() / np.abs(ana).max())