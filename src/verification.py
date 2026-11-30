"""Verification du simulateur de poutre : les trois controles de la spec.

Les references analytiques sont RECALCULEES ici (racines de cos x cosh x + 1 = 0
et de tan x = tanh x), jamais recopiees a quatre decimales : avec f ~ (beta L)^2,
un arrondi a 1,8751 plafonne tout ecart mesurable a 4,3e-6 relatif.

Aucune fonction de ce module n'appelle beam_fem pour calculer sa reference :
un oracle qui partage du code avec le calcul teste se decale avec lui.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

# geometrie fixee par la spec
L_BEAM, B_BEAM, RHO = 0.300, 0.030, 2780.0
K_CLAMP = 1.0e9          # raideur jugee "infinie" : 6e7 fois EI/L, et conditionnement ~700
MAILLAGES = (2, 5, 10, 20, 50)


def racine_console() -> float:
    """Premiere racine de cos(x)cosh(x) + 1 = 0. Tabulee a 1,8751."""
    return brentq(lambda x: np.cos(x) * np.cosh(x) + 1.0, 1.5, 2.5, xtol=1e-14, rtol=1e-15)


def racine_appui_libre() -> float:
    """Premiere racine non nulle de tan(x) = tanh(x). Tabulee a 3,9266."""
    return brentq(lambda x: np.tan(x) - np.tanh(x), 3.5, 4.3, xtol=1e-14, rtol=1e-15)


def frequence_analytique(beta_L: float, E_Pa: float, t_mm: float) -> float:
    """f = (beta L)^2 sqrt(EI / (rho A L^4)) / 2 pi, en Hz. Reference independante du FEM."""
    t = t_mm * 1e-3
    I = B_BEAM * t**3 / 12.0
    A = B_BEAM * t
    return beta_L**2 * np.sqrt(E_Pa * I / (RHO * A * L_BEAM**4)) / (2 * np.pi)


def etude_convergence(E_Pa=71e9, t_mm=3.0, maillages=MAILLAGES):
    """Controle 1 : f_1 contre le nombre d'elements, encastrement quasi parfait."""
    from beam_fem import f1
    f_ref = frequence_analytique(racine_console(), E_Pa, t_mm)
    lignes = []
    for ne in maillages:
        v = f1(E_Pa, t_mm, K_CLAMP, 0.0, ne=ne)
        lignes.append(dict(ne=ne, f1=float(v), ecart_relatif=float(abs(v - f_ref) / f_ref)))
    for i in range(1, len(lignes)):
        a, b = lignes[i - 1]["f1"], lignes[i]["f1"]
        lignes[i]["variation_relative"] = float(abs(b - a) / b)
    lignes[0]["variation_relative"] = float("nan")
    return dict(f_reference_Hz=float(f_ref), beta_L=float(racine_console()), lignes=lignes)


def controle_solution_analytique(E_Pa=71e9, t_mm=3.0, ne=20):
    """Controle 2 : console parfaite sans masse de bout."""
    from beam_fem import f1
    f_ref = frequence_analytique(racine_console(), E_Pa, t_mm)
    v = f1(E_Pa, t_mm, K_CLAMP, 0.0, ne=ne)
    return dict(ne=ne, f1=float(v), f_reference_Hz=float(f_ref),
                ecart_relatif=float(abs(v - f_ref) / f_ref))


def controle_limite_basse(E_Pa=71e9, t_mm=3.0, ne=20, k_theta=1e-12):
    """Controle 3 : mode de corps rigide, et premier mode elastique en appui-libre.

    Le critere sur le mode de corps rigide est SANS DIMENSION (f1/f2) : un seuil
    absolu en Hz serait plus serre que la borne de bruit de la resolution propre.
    """
    from beam_fem import freqs
    f = freqs(ne, E_Pa, t_mm, k_theta, 0.0, nmodes=3)
    f_el = frequence_analytique(racine_appui_libre(), E_Pa, t_mm)
    return dict(f1=float(f[0]), f2=float(f[1]), rapport=float(f[0] / f[1]),
                f_elastique_reference_Hz=float(f_el),
                ecart_relatif_f2=float(abs(f[1] - f_el) / f_el),
                beta_L=float(racine_appui_libre()))


def figure_convergence(chemin="rapport/figures/convergence.png"):
    """La figure de convergence du rapport. Produite ici, pas au moment de rediger."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conv = etude_convergence()
    ne = [l["ne"] for l in conv["lignes"]]
    err = [l["ecart_relatif"] for l in conv["lignes"]]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=160)
    ax.loglog(ne, err, "o-", color="#1D6684")
    ax.set_xlabel("nombre d'elements $n_e$")
    ax.set_ylabel("ecart relatif a la solution analytique")
    ax.set_title(f"Convergence en maillage — reference $\\beta_1 L$ = {conv['beta_L']:.10f}")
    ax.grid(True, which="both", alpha=0.3)
    for x, y in zip(ne, err):
        ax.annotate(f"{y:.1e}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    fig.savefig(chemin)
    plt.close(fig)
    return chemin


if __name__ == "__main__":
    import json, sys
    sys.path.insert(0, "src")
    rapport = dict(convergence=etude_convergence(),
                   analytique=controle_solution_analytique(),
                   limite_basse=controle_limite_basse())
    print(json.dumps(rapport, indent=1))
    print("figure ->", figure_convergence())
