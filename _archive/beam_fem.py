"""
src/beam_fem.py — Simulateur elements finis : poutre d'Euler-Bernoulli
encastree-libre avec raideur de rotation a l'encastrement et masse ponctuelle
en bout. Lot L4 du projet "Metamodele a incertitude calibree".

Convention des degres de liberte, AVANT conditions aux limites :
    [w_0, theta_0, w_1, theta_1, ..., w_ne, theta_ne]
    w     : deplacement transverse (m)
    theta : rotation de section (rad)
Le noeud 0 est l'encastrement, le noeud n_e l'extremite libre. La numerotation
part de 0 : le noeud 1 de la spec est le noeud 0 ici.

Conditions aux limites : w_0 = 0, donc le degre de liberte 0 est elimine.
theta_0 reste LIBRE et porte la raideur k_theta. C'est ce choix qui permet de
balayer toute la transition encastrement parfait <-> appui simple avec un seul
scalaire, et c'est pourquoi il reste 2*n_e + 1 degres de liberte et non 2*n_e.

Grandeur d'interet du projet : y = f_1, premiere frequence propre (Hz).

Interface : scalaires en entree, tableau NumPy en sortie pour f1_batch, de
facon a se brancher directement sur un plan d'experience X de forme (N, 4).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

# --- Constantes geometriques et materielles fixees par la spec ----------------
L_DEFAULT = 0.300        # m      longueur de la poutre
B_DEFAULT = 0.030        # m      largeur de section
RHO_DEFAULT = 2780.0     # kg/m3  alliage d'aluminium
N_E_DEFAULT = 20         # -      nombre d'elements retenu pour la generation

# --- Racines des equations transcendantes de la solution continue -------------
# cos(bL) cosh(bL) + 1 = 0        -> console encastree-libre
# tan(bL) = tanh(bL), 1re non nulle -> appui simple-libre, 1er mode ELASTIQUE
# Valeurs calculees en precision etendue (mpmath, 40 chiffres) puis arrondies.
BETA_L_CANTILEVER = 1.8751040687119612
BETA_L_PINNED_FREE = 3.9266023120479188


# ============================ geometrie de section ============================

def section_properties(b: float, t: float) -> tuple[float, float]:
    """Section rectangulaire : aire A (m2) et moment quadratique I (m4)."""
    return b * t, b * t ** 3 / 12.0


# ========================== groupements adimensionnels ========================

def kappa(k_theta: float, t: float, E: float,
          L: float = L_DEFAULT, b: float = B_DEFAULT) -> float:
    """Raideur de liaison adimensionnelle kappa = k_theta * L / (E I).

    ATTENTION. kappa ne resume PAS a lui seul la reponse des que m_p != 0 :
    il faut aussi le rapport de masse gamma ci-dessous. A kappa = 10 fixe et
    m_p = 0.10 kg, passer t de 2 a 4 mm change la frequence adimensionnelle
    de 29 %. Voir le cours du lot L4, section 6.
    """
    _, I = section_properties(b, t)
    return k_theta * L / (E * I)


def gamma(m_p: float, t: float, L: float = L_DEFAULT,
          b: float = B_DEFAULT, rho: float = RHO_DEFAULT) -> float:
    """Rapport de la masse de bout a la masse de la poutre : m_p / (rho A L)."""
    A, _ = section_properties(b, t)
    return m_p / (rho * A * L)


def k_theta_from_kappa(kappa_cible: float, t: float, E: float,
                       L: float = L_DEFAULT, b: float = B_DEFAULT) -> float:
    """Raideur de liaison (N.m/rad) realisant un kappa vise, pour ces parametres."""
    _, I = section_properties(b, t)
    return kappa_cible * E * I / L


# ============================ matrices elementaires ===========================

def element_stiffness(EI: float, le: float) -> np.ndarray:
    """Raideur elementaire (4, 4), integrale de EI H'' H''^T sur l'element.

    Degres de liberte ordonnes [w_1, theta_1, w_2, theta_2].
    Unites melangees : N/m, N/rad, N.m/rad.
    """
    return (EI / le ** 3) * np.array([
        [12.0,          6.0 * le,      -12.0,          6.0 * le],
        [6.0 * le,      4.0 * le ** 2, -6.0 * le,      2.0 * le ** 2],
        [-12.0,        -6.0 * le,       12.0,         -6.0 * le],
        [6.0 * le,      2.0 * le ** 2, -6.0 * le,      4.0 * le ** 2],
    ])


def element_mass(rhoA: float, le: float) -> np.ndarray:
    """Masse elementaire coherente (4, 4), integrale de rhoA H H^T sur l'element.

    Coherente et non localisee : la localisee donne -0.115 % a n_e = 20 et
    echouerait au critere de 0.1 % du lot L5. Unites : kg, kg.m, kg.m2.
    """
    return (rhoA * le / 420.0) * np.array([
        [156.0,        22.0 * le,      54.0,        -13.0 * le],
        [22.0 * le,     4.0 * le ** 2, 13.0 * le,    -3.0 * le ** 2],
        [54.0,         13.0 * le,     156.0,        -22.0 * le],
        [-13.0 * le,   -3.0 * le ** 2, -22.0 * le,    4.0 * le ** 2],
    ])


# ================================ assemblage ==================================

def assemble(n_e: int, L: float, EI: float, rhoA: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """Assemblage par table de connectivite, AVANT conditions aux limites.

    Retourne K, M de forme (2*(n_e+1), 2*(n_e+1)).
    L'assertion de symetrie est le filet qui attrape une erreur de table de
    connectivite : sans elle, l'erreur ne se voit qu'a la fin, sur une
    frequence invraisemblable.
    """
    if n_e < 1:
        raise ValueError("n_e doit valoir au moins 1")
    ndof = 2 * (n_e + 1)
    le = L / n_e
    Ke = element_stiffness(EI, le)
    Me = element_mass(rhoA, le)

    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    for e in range(n_e):
        d = np.arange(2 * e, 2 * e + 4)
        ix = np.ix_(d, d)
        K[ix] += Ke
        M[ix] += Me

    assert np.allclose(K, K.T, rtol=1e-14, atol=0.0), "K assemblee non symetrique"
    assert np.allclose(M, M.T, rtol=1e-14, atol=0.0), "M assemblee non symetrique"
    return K, M


def apply_boundary_conditions(K: np.ndarray, M: np.ndarray, n_e: int,
                              k_theta: float, m_p: float
                              ) -> tuple[np.ndarray, np.ndarray]:
    """Conditions aux limites du projet. Retourne (2*n_e+1, 2*n_e+1).

    - k_theta (N.m/rad) ajoute au seul terme diagonal (theta_0, theta_0),
      c'est-a-dire l'indice 1 : mise a jour de rang 1 issue de l'energie
      (1/2) k_theta theta_0^2 ;
    - m_p (kg) ajoute au terme diagonal du DEPLACEMENT du dernier noeud,
      jamais a sa rotation ;
    - w_0 = 0 : le degre de liberte 0, et lui seul, est elimine.
    """
    K = K.copy()
    M = M.copy()
    K[1, 1] += k_theta
    M[2 * n_e, 2 * n_e] += m_p
    free = np.arange(1, K.shape[0])
    ix = np.ix_(free, free)
    return K[ix], M[ix]


# ================================ resolution ==================================

def frequencies(k_theta: float, t: float, E: float, m_p: float,
                n_e: int = N_E_DEFAULT, L: float = L_DEFAULT,
                b: float = B_DEFAULT, rho: float = RHO_DEFAULT,
                n_modes: int | None = None) -> np.ndarray:
    """Frequences propres croissantes (Hz) de K phi = omega^2 M phi.

    eigh et non eig(inv(M) @ K) : K et M sont symetriques et M est definie
    positive (elle porte une energie cinetique), donc Cholesky ramene le
    probleme a une matrice symetrique. Valeurs propres reelles garanties et
    modes M-orthogonaux.

    Quand k_theta -> 0, le premier mode est un mode de corps rigide a
    frequence nulle : il est conserve dans la sortie. Sa valeur propre peut
    sortir legerement negative, d'ou le clip avant la racine.
    """
    A, I = section_properties(b, t)
    K, M = assemble(n_e, L, E * I, rho * A)
    Kc, Mc = apply_boundary_conditions(K, M, n_e, k_theta, m_p)
    omega2 = np.clip(eigh(Kc, Mc, eigvals_only=True), 0.0, None)
    f = np.sqrt(omega2) / (2.0 * np.pi)
    return f if n_modes is None else f[:n_modes]


def f1(k_theta: float, t: float, E: float, m_p: float, **kw) -> float:
    """Premiere frequence propre (Hz). k_theta : N.m/rad, t : m, E : Pa, m_p : kg."""
    return float(frequencies(k_theta, t, E, m_p, n_modes=1, **kw)[0])


def f1_batch(params: np.ndarray, **kw) -> np.ndarray:
    """Evaluation sur un plan d'experience.

    params : (N, 4), colonnes [k_theta, t, E, m_p]  ->  retour (N,) en Hz.
    """
    params = np.atleast_2d(np.asarray(params, dtype=float))
    assert params.ndim == 2 and params.shape[1] == 4, \
        f"attendu (N, 4), recu {params.shape}"
    out = np.empty(params.shape[0])
    for i, (kt, t_, E_, mp_) in enumerate(params):
        out[i] = f1(kt, t_, E_, mp_, **kw)
    return out


def mode_shape(k_theta: float, t: float, E: float, m_p: float, mode: int = 0,
               n_e: int = N_E_DEFAULT, L: float = L_DEFAULT,
               b: float = B_DEFAULT, rho: float = RHO_DEFAULT
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """Deformee d'un mode : abscisses des noeuds (m), w normalise, frequence (Hz)."""
    A, I = section_properties(b, t)
    K, M = assemble(n_e, L, E * I, rho * A)
    Kc, Mc = apply_boundary_conditions(K, M, n_e, k_theta, m_p)
    omega2, V = eigh(Kc, Mc)
    phi = np.concatenate(([0.0], V[:, mode]))      # on remet w_0 = 0
    w = phi[0::2]
    return (np.linspace(0.0, L, n_e + 1), w / w[np.argmax(np.abs(w))],
            float(np.sqrt(max(omega2[mode], 0.0)) / (2.0 * np.pi)))


# ========================= references analytiques =============================

def _f_analytic(beta_L: float, t: float, E: float,
                L: float = L_DEFAULT, b: float = B_DEFAULT,
                rho: float = RHO_DEFAULT) -> float:
    A, I = section_properties(b, t)
    return float(beta_L ** 2 * np.sqrt(E * I / (rho * A * L ** 4)) / (2.0 * np.pi))


def f1_cantilever_analytic(t: float, E: float, **kw) -> float:
    """Console parfaitement encastree, sans masse de bout. Solution continue."""
    return _f_analytic(BETA_L_CANTILEVER, t, E, **kw)


def f1_pinned_free_analytic(t: float, E: float, **kw) -> float:
    """Appui simple-libre, premier mode ELASTIQUE (hors mode de corps rigide)."""
    return _f_analytic(BETA_L_PINNED_FREE, t, E, **kw)


if __name__ == "__main__":
    t, E = 3e-3, 71e9

    print("=== Balayage de la raideur de liaison, a geometrie nominale ===")
    print("  f1 est la plus basse frequence, f2 la suivante. Deux jeux de colonnes :")
    print("  sans masse de bout, puis avec la masse nominale du plan d'experience.")
    print()
    print("  log10(kappa)   k_theta (N.m/rad) |      m_p = 0 kg   |   m_p = 0,10 kg")
    print("                                   |    f1       f2    |    f1       f2")
    for exp in range(-2, 9):
        kt = k_theta_from_kappa(10.0 ** exp, t, E)
        a = frequencies(kt, t, E, 0.00, n_modes=2)
        b = frequencies(kt, t, E, 0.10, n_modes=2)
        print(f"  {exp:+3d}          {kt:15.4g}   | {a[0]:7.3f} {a[1]:8.2f}  | {b[0]:7.3f} {b[1]:8.2f}")

    print()
    print("  Asymptotes, a m_p = 0 :")
    print(f"    kappa -> infini : f1 tend vers la console           {f1_cantilever_analytic(t, E):8.3f} Hz")
    print( "    kappa -> 0      : f1 tend vers 0 comme sqrt(kappa), mode de corps rigide")
    print(f"                      f2 tend vers l'appui simple-libre {f1_pinned_free_analytic(t, E):8.3f} Hz")
    print()
    print("  A LIRE : la valeur appui simple-libre est l'asymptote de f2, jamais de f1.")
    print("  Et c'est la colonne m_p = 0,10 kg que le metamodele doit apprendre, pas l'autre.")
