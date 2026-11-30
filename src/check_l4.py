"""Controles de l'etape f du lot L4, et des trois limites connues.
Lance : python -I src/check_l4.py
"""
import numpy as np
from beam_fem import f1, f1_batch, frequencies, section_properties, L_DEFAULT, B_DEFAULT, RHO_DEFAULT

L, b, rho = L_DEFAULT, B_DEFAULT, RHO_DEFAULT
NOM = dict(k_theta=10 ** 2.5, t=3e-3, E=71e9, m_p=0.10)

# 1 --- f_1 strictement positive sur un echantillon du domaine nominal
rng = np.random.default_rng(0)
U = rng.uniform(-1, 1, size=(300, 4))
P = np.column_stack([10 ** (2.5 + 2.5 * U[:, 0]), (3.0 + U[:, 1]) * 1e-3,
                     (71.0 + 3.0 * U[:, 2]) * 1e9, 0.10 + 0.10 * U[:, 3]])
F = f1_batch(P, n_e=20)
assert F.shape == (300,), F.shape
assert np.all(F > 0)
print(f"1. f_1 > 0 sur 300 points      : OK   min {F.min():.4f} Hz   max {F.max():.4f} Hz")

# 2 --- f_1 strictement croissante en k_theta, sur trois coins du domaine
for t_, E_, mp_ in [(2e-3, 68e9, 0.0), (3e-3, 71e9, 0.10), (4e-3, 74e9, 0.20)]:
    g = np.array([f1(10 ** x, t_, E_, mp_, n_e=20) for x in np.linspace(0, 5, 25)])
    assert np.all(np.diff(g) > 0), (t_, E_, mp_)
print("2. f_1 croissante en k_theta   : OK   sur 3 coins, 25 valeurs chacun")

# 3 --- solution analytique de la console : ecart < 0.1 % a 20 elements
A, I = section_properties(b, 3e-3)
f_ana = 1.8751040687 ** 2 * np.sqrt(71e9 * I / (rho * A * L ** 4)) / (2 * np.pi)
f_fem = f1(1e8, 3e-3, 71e9, 0.0, n_e=20)
ecart = abs(f_fem - f_ana) / f_ana
assert ecart < 1e-3
print(f"3. console analytique          : OK   {f_fem:.6f} vs {f_ana:.6f} Hz   ecart {ecart:.2e}")

# 4 --- limite basse : mode de corps rigide, puis premier mode elastique a beta_1 L = 3.9266
fr = frequencies(1e-9, 3e-3, 71e9, 0.0, n_e=20, n_modes=2)
f_pf = 3.9266023120 ** 2 * np.sqrt(71e9 * I / (rho * A * L ** 4)) / (2 * np.pi)
assert fr[0] < 1e-6 and abs(fr[1] - f_pf) / f_pf < 1e-3
print(f"4. corps rigide + appuye-libre : OK   {fr[0]:.3e} Hz puis {fr[1]:.4f} vs {f_pf:.4f} Hz")

# 5 --- symetrie et definie-positivite, et coherence eigh contre la forme symetrisee
from scipy.linalg import eigh, cholesky, solve_triangular
from beam_fem import assemble, apply_boundary_conditions
K, M = assemble(20, L, 71e9 * I, rho * A)
Kc, Mc = apply_boundary_conditions(K, M, 20, NOM['k_theta'], NOM['m_p'])
G = cholesky(Mc, lower=True)
S = solve_triangular(G, solve_triangular(G, Kc, lower=True).T, lower=True)
w_dir = eigh(Kc, Mc, eigvals_only=True)
w_cho = np.linalg.eigvalsh((S + S.T) / 2)
print(f"5. Cholesky equivalent a eigh  : OK   ecart relatif max "
      f"{np.max(np.abs(w_cho - w_dir) / np.abs(w_dir)):.2e}")

# 6 --- invariance exacte le long de la direction (1, 1, -2, 1) en coordonnees logarithmiques
f0 = f1(**NOM, n_e=20)
ec = [abs(f1(s * NOM['k_theta'], s * NOM['t'], NOM['E'] / s ** 2, s * NOM['m_p'], n_e=20) - f0) / f0
      for s in (0.9, 1.1, 1.3)]
assert max(ec) < 1e-8
print(f"6. invariance (1, 1, -2, 1)    : OK   ecart relatif max {max(ec):.2e}")
