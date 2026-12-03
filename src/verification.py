"""src/verification.py — Verification du simulateur : les trois controles de la spec.

Ecrit contre l'interface de src/beam_fem.py du lot L4 :
    f1(k_theta, t, E, m_p, n_e=20)        t en METRES, E en PASCALS
    frequencies(..., n_modes=None)
    f1_cantilever_analytic(t, E) / f1_pinned_free_analytic(t, E)

POURQUOI CE MODULE RECALCULE SES PROPRES REFERENCES.
beam_fem expose deja f1_cantilever_analytic et BETA_L_CANTILEVER. Mais ces
helpers appellent section_properties(), que frequencies() appelle aussi : une
erreur dans A ou I decalerait le calcul ET sa reference a l'identique, et
resterait invisible. C'est exactement l'erreur trouvee au lot L5 (moment
quadratique divise par 6). Les references ci-dessous ne partagent donc AUCUNE
ligne avec beam_fem : racines par brentq, aire et inertie en dur.
Le controle croise entre les deux voies est le premier test, et il transforme
ce risque en ecart mesure.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

# geometrie fixee par la spec, recopiee et non importee : c'est le propos
L_REF, B_REF, RHO_REF = 0.300, 0.030, 2780.0
KAPPA_ENCASTRE = 1.0e8      # encastrement juge parfait : 1e8 fois la raideur de flexion
MAILLAGES = (2, 5, 10, 20, 50)


def racine_console() -> float:
    """Premiere racine de cos(x) cosh(x) + 1 = 0. Tabulee a 1,8751."""
    return brentq(lambda x: np.cos(x) * np.cosh(x) + 1.0, 1.5, 2.5, xtol=1e-14, rtol=1e-15)


def racine_appui_libre() -> float:
    """Premiere racine non nulle de tan(x) = tanh(x). Tabulee a 3,9266."""
    return brentq(lambda x: np.tan(x) - np.tanh(x), 3.5, 4.3, xtol=1e-14, rtol=1e-15)


def frequence_analytique(beta_L: float, t_m: float, E_Pa: float) -> float:
    """f = (beta L)^2 sqrt(EI / (rho A L^4)) / 2 pi, en Hz. A et I en dur."""
    A = B_REF * t_m
    I = B_REF * t_m ** 3 / 12.0
    return float(beta_L ** 2 * np.sqrt(E_Pa * I / (RHO_REF * A * L_REF ** 4)) / (2.0 * np.pi))


def raideur_encastrement(t_m: float, E_Pa: float, kappa_cible: float = KAPPA_ENCASTRE) -> float:
    """k_theta (N.m/rad) realisant kappa = k_theta L /(E I) vise. Calcul local.

    On passe par kappa plutot que par un 1e14 arbitraire : a 1e14 le
    conditionnement de K devient tel que le maillage a 50 elements est MOINS
    exact que celui a 20 (lecon du lot L4).
    """
    I = B_REF * t_m ** 3 / 12.0
    return kappa_cible * E_Pa * I / L_REF


# ----------------------------------------------------------- controle croise
def controle_croise_des_references(t_m=3e-3, E_Pa=71e9) -> dict:
    """Les references de beam_fem contre celles recalculees ici, sans code commun."""
    from beam_fem import (BETA_L_CANTILEVER, BETA_L_PINNED_FREE,
                          f1_cantilever_analytic, f1_pinned_free_analytic)
    rc, rp = racine_console(), racine_appui_libre()
    return dict(
        racine_console=dict(beam_fem=BETA_L_CANTILEVER, recalculee=rc,
                            ecart_relatif=abs(BETA_L_CANTILEVER - rc) / rc),
        racine_appui=dict(beam_fem=BETA_L_PINNED_FREE, recalculee=rp,
                          ecart_relatif=abs(BETA_L_PINNED_FREE - rp) / rp),
        f_console=dict(beam_fem=f1_cantilever_analytic(t_m, E_Pa),
                       recalculee=frequence_analytique(rc, t_m, E_Pa),
                       ecart_relatif=abs(f1_cantilever_analytic(t_m, E_Pa)
                                         - frequence_analytique(rc, t_m, E_Pa))
                       / frequence_analytique(rc, t_m, E_Pa)),
        f_appui=dict(beam_fem=f1_pinned_free_analytic(t_m, E_Pa),
                     recalculee=frequence_analytique(rp, t_m, E_Pa),
                     ecart_relatif=abs(f1_pinned_free_analytic(t_m, E_Pa)
                                       - frequence_analytique(rp, t_m, E_Pa))
                     / frequence_analytique(rp, t_m, E_Pa)))


# ------------------------------------------------ controle 1 : convergence
def etude_convergence(t_m=3e-3, E_Pa=71e9, maillages=MAILLAGES) -> dict:
    from beam_fem import f1
    f_ref = frequence_analytique(racine_console(), t_m, E_Pa)
    k_inf = raideur_encastrement(t_m, E_Pa)
    lignes = []
    for n_e in maillages:
        v = f1(k_inf, t_m, E_Pa, 0.0, n_e=n_e)
        lignes.append(dict(n_e=n_e, f1=float(v), ecart_relatif=abs(v - f_ref) / f_ref))
    for i in range(1, len(lignes)):
        a, b = lignes[i - 1]["f1"], lignes[i]["f1"]
        lignes[i]["variation_relative"] = float(abs(b - a) / b)
    lignes[0]["variation_relative"] = float("nan")
    return dict(f_reference_Hz=f_ref, beta_L=racine_console(),
                k_theta_encastrement=k_inf, kappa=KAPPA_ENCASTRE, lignes=lignes)


# ------------------------------------- controle 2 : solution analytique
def controle_solution_analytique(t_m=3e-3, E_Pa=71e9, n_e=20) -> dict:
    from beam_fem import f1
    f_ref = frequence_analytique(racine_console(), t_m, E_Pa)
    v = f1(raideur_encastrement(t_m, E_Pa), t_m, E_Pa, 0.0, n_e=n_e)
    return dict(n_e=n_e, f1=float(v), f_reference_Hz=f_ref,
                ecart_relatif=abs(v - f_ref) / f_ref)


# ----------------------------------------- controle 3 : limite basse
def controle_limite_basse(t_m=3e-3, E_Pa=71e9, n_e=20, k_theta=1e-12) -> dict:
    """Mode de corps rigide, et premier mode elastique en appui-libre.

    Le critere sur le corps rigide est SANS DIMENSION (f1/f2) : un seuil absolu
    en Hz serait plus serre que la borne de bruit de la resolution propre et ne
    tiendrait que par chance (lecon du lot L5).
    """
    from beam_fem import frequencies
    f = frequencies(k_theta, t_m, E_Pa, 0.0, n_e=n_e, n_modes=3)
    f_el = frequence_analytique(racine_appui_libre(), t_m, E_Pa)
    return dict(f1=float(f[0]), f2=float(f[1]), f3=float(f[2]),
                rapport=float(f[0] / f[1]),
                f_elastique_reference_Hz=f_el,
                ecart_relatif_f2=abs(f[1] - f_el) / f_el,
                beta_L=racine_appui_libre())


# ---------------------------------------------------------------- la figure
def figure_convergence(chemin="rapport/figures/convergence.png") -> str:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conv = etude_convergence()
    n_e = [l["n_e"] for l in conv["lignes"]]
    err = [l["ecart_relatif"] for l in conv["lignes"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
    ax.loglog(n_e, err, "o-", color="#1D6684", lw=1.8, ms=6)
    ax.set_xlabel(r"nombre d'elements $n_e$")
    ax.set_ylabel("ecart relatif a la solution continue")
    ax.set_title(r"Convergence en maillage — $\beta_1 L$ = "
                 f"{conv['beta_L']:.10f}, " r"$\kappa$ = " f"{conv['kappa']:.0e}")
    ax.grid(True, which="both", alpha=0.3)
    for x, y in zip(n_e, err):
        ax.annotate(f"{y:.1e}", (x, y), textcoords="offset points", xytext=(7, 7), fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    fig.savefig(chemin)
    plt.close(fig)
    return chemin


if __name__ == "__main__":
    import json
    print(json.dumps(dict(controle_croise=controle_croise_des_references(),
                          convergence=etude_convergence(),
                          analytique=controle_solution_analytique(),
                          limite_basse=controle_limite_basse()), indent=1))
    print("figure ->", figure_convergence())
