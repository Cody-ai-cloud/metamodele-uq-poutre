"""Simulateur de dynamique des structures.

Poutre d'Euler-Bernoulli encastree-libre, discretisee en elements de poutre
a 2 noeuds et 2 DDL par noeud, avec :
  - une raideur de rotation k_theta a l'encastrement (liaison vissee),
  - une masse ponctuelle m_p en bout.

Convention des DDL, avant application des conditions limites :
    [w_0, theta_0, w_1, theta_1, ..., w_ne, theta_ne]
    w     : deplacement transverse (m)
    theta : rotation (rad)

Condition limite : w_0 = 0 (le DDL 0 est elimine). theta_0 reste LIBRE et
porte la raideur k_theta. C'est ce choix qui permet de balayer toute la
transition encastrement parfait <-> appui simple avec un seul scalaire.

Grandeur d'interet du projet : f_1, premiere frequence propre (Hz).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import eigh

# Racines de cos(bL)cosh(bL) + 1 = 0 (console) et tan(bL) = tanh(bL)
# (appui simple-libre, premier mode elastique).
BETA_L_CANTILEVER = 1.8751040687119612
BETA_L_PINNED_FREE = 3.9266023120680416


@dataclass(frozen=True)
class BeamParams:
    """Parametres du modele. Unites SI strictes."""

    L: float = 0.300        # longueur (m)
    b: float = 0.030        # largeur de section (m)
    t: float = 0.003        # epaisseur de section (m)
    E: float = 71.0e9       # module d'Young (Pa)
    rho: float = 2780.0     # masse volumique (kg/m3)
    k_theta: float = 1.0e3  # raideur de rotation de la liaison (N.m/rad)
    m_p: float = 0.0        # masse ponctuelle en bout (kg)

    @property
    def area(self) -> float:
        """Aire de section A (m2)."""
        return self.b * self.t

    @property
    def inertia(self) -> float:
        """Moment d'inertie de section I (m4), section rectangulaire."""
        return self.b * self.t ** 3 / 12.0

    @property
    def EI(self) -> float:
        """Rigidite de flexion (N.m2)."""
        return self.E * self.inertia

    @property
    def rhoA(self) -> float:
        """Masse lineique (kg/m)."""
        return self.rho * self.area

    @property
    def kappa(self) -> float:
        """Groupement adimensionnel kappa = k_theta * L / EI.

        C'est de lui seul que depend la transition, a geometrie donnee.
        A verifier dans la figure 3 du rapport.
        """
        return self.k_theta * self.L / self.EI


def k_theta_from_kappa(p: BeamParams, kappa: float) -> float:
    """Raideur de liaison correspondant a un kappa vise, pour ces parametres."""
    return kappa * p.EI / p.L


def element_stiffness(EI: float, le: float) -> np.ndarray:
    """Matrice de raideur elementaire, 4x4."""
    return (EI / le ** 3) * np.array([
        [12.0,      6.0 * le,  -12.0,      6.0 * le],
        [6.0 * le,  4.0 * le ** 2, -6.0 * le, 2.0 * le ** 2],
        [-12.0,    -6.0 * le,   12.0,     -6.0 * le],
        [6.0 * le,  2.0 * le ** 2, -6.0 * le, 4.0 * le ** 2],
    ])


def element_mass(rhoA: float, le: float) -> np.ndarray:
    """Matrice de masse elementaire coherente (consistent mass), 4x4."""
    return (rhoA * le / 420.0) * np.array([
        [156.0,      22.0 * le,   54.0,     -13.0 * le],
        [22.0 * le,   4.0 * le ** 2, 13.0 * le, -3.0 * le ** 2],
        [54.0,       13.0 * le,  156.0,     -22.0 * le],
        [-13.0 * le, -3.0 * le ** 2, -22.0 * le, 4.0 * le ** 2],
    ])


def assemble(p: BeamParams, n_elem: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Assemble K et M, applique k_theta, m_p et la condition limite w_0 = 0.

    Retourne (K, M) de taille (2 * n_elem + 1, 2 * n_elem + 1).
    """
    if n_elem < 1:
        raise ValueError("n_elem doit valoir au moins 1")

    n_dof = 2 * (n_elem + 1)
    le = p.L / n_elem

    Ke = element_stiffness(p.EI, le)
    Me = element_mass(p.rhoA, le)

    K = np.zeros((n_dof, n_dof))
    M = np.zeros((n_dof, n_dof))
    for e in range(n_elem):
        d = np.arange(2 * e, 2 * e + 4)
        K[np.ix_(d, d)] += Ke
        M[np.ix_(d, d)] += Me

    # Ressort de rotation sur theta_0 : UN seul terme diagonal.
    K[1, 1] += p.k_theta

    # Masse ponctuelle sur le DDL de deplacement du dernier noeud.
    M[n_dof - 2, n_dof - 2] += p.m_p

    # Condition limite w_0 = 0 : on elimine le DDL 0.
    free = np.arange(1, n_dof)
    return K[np.ix_(free, free)], M[np.ix_(free, free)]


def natural_frequencies(
    p: BeamParams, n_elem: int = 20, n_modes: int = 3
) -> np.ndarray:
    """Frequences propres (Hz), triees croissantes, les n_modes premieres.

    Resout K phi = omega^2 M phi. Quand k_theta -> 0, le premier mode est un
    mode de corps rigide a frequence nulle : il est conserve dans la sortie.
    """
    K, M = assemble(p, n_elem)
    omega2 = eigh(K, M, eigvals_only=True)
    omega2 = np.clip(omega2, 0.0, None)  # garde-fou : -1e-20 numerique
    return np.sqrt(omega2[:n_modes]) / (2.0 * np.pi)


def f1(p: BeamParams, n_elem: int = 20) -> float:
    """Grandeur d'interet du projet : premiere frequence propre (Hz)."""
    return float(natural_frequencies(p, n_elem=n_elem, n_modes=1)[0])


def _f_analytic(p: BeamParams, beta_L: float) -> float:
    omega = beta_L ** 2 * np.sqrt(p.EI / (p.rhoA * p.L ** 4))
    return float(omega / (2.0 * np.pi))


def f1_cantilever_analytic(p: BeamParams) -> float:
    """Reference : console parfaitement encastree, sans masse ponctuelle."""
    return _f_analytic(p, BETA_L_CANTILEVER)


def f1_pinned_free_analytic(p: BeamParams) -> float:
    """Reference : appui simple-libre, premier mode ELASTIQUE (hors corps rigide)."""
    return _f_analytic(p, BETA_L_PINNED_FREE)


if __name__ == "__main__":
    base = BeamParams(m_p=0.0)

    print("=== Verification 1 : convergence en maillage (kappa = 1e8) ===")
    p_clamped = replace(base, k_theta=k_theta_from_kappa(base, 1.0e8))
    ref = f1(p_clamped, n_elem=50)
    for ne in (2, 5, 10, 20, 50):
        val = f1(p_clamped, n_elem=ne)
        print(f"  n_elem = {ne:3d} : f1 = {val:10.4f} Hz   ecart au plus fin = {abs(val - ref) / ref:.2e}")

    print("\n=== Verification 2 : limite console ===")
    ana = f1_cantilever_analytic(p_clamped)
    num = f1(p_clamped, n_elem=20)
    print(f"  analytique = {ana:10.4f} Hz")
    print(f"  numerique  = {num:10.4f} Hz")
    print(f"  ecart relatif = {abs(num - ana) / ana:.3e}")

    print("\n=== Verification 3 : limite appui simple-libre (k_theta = 0) ===")
    p_pinned = replace(base, k_theta=0.0)
    f = natural_frequencies(p_pinned, n_elem=20, n_modes=2)
    ana = f1_pinned_free_analytic(p_pinned)
    print(f"  mode 1 (corps rigide attendu ~ 0) = {f[0]:.3e} Hz")
    print(f"  mode 2 numerique  = {f[1]:10.4f} Hz")
    print(f"  mode 2 analytique = {ana:10.4f} Hz")
    print(f"  ecart relatif = {abs(f[1] - ana) / ana:.3e}")

    print("\n=== La transition, celle que le metamodele doit apprendre ===")
    print("  log10(kappa)      f1 (Hz)")
    for exp in range(-2, 9):
        p_k = replace(base, k_theta=k_theta_from_kappa(base, 10.0 ** exp))
        print(f"  {exp:+3d}          {f1(p_k):10.4f}")
