"""src/figures.py (lot L17, avec les figures de controle des lots L15 et L16).

Une commande regenere tout, depuis la racine :   python src/figures.py
Entrees : data/predictions.npz (tools/evaluer_modeles.py), data/doe.npz, data/hyperparams_m1.json.
Sorties : rapport/figures/*.png et *.pdf, et data/tableau_metriques.json (toutes les metriques,
par modele x taille N x graine x coquille). Aucun chiffre n'est recopie a la main.

Les trois figures du dossier (spec section 6) :
  figure1_couverture   couverture a 95 % par coquille, trois modeles, N = N_FIG1, barres = min-max sur 3 graines ;
  figure2_taille       couverture en fonction de N, a coquille fixee S2 ;
  figure3_structure    longueurs ARD apprises (N = 400) et nuage de f_1 contre log10 kappa.
Figures de controle (pas pour le dossier) :
  l15_parts_variance   M2 : ecart-type aleatoire, epistemique, et erreur, contre d(u) ;
  l16_fiabilite        diagrammes de fiabilite par coquille, trois modeles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import calibration as C          # noqa: E402
import doe as P                  # noqa: E402
import beam_fem as B             # noqa: E402

MODELES = ("M0", "M1", "M2")
NOMS = {"M0": "M0 Ridge", "M1": "M1 processus gaussien", "M2": "M2 deep ensemble"}
COUL = {"M0": "#8a8f98", "M1": "#1d5fd6", "M2": "#e0115f"}
TAILLES, GRAINES, COQ = (50, 100, 200, 400), (0, 1, 2), ("S0", "S1", "S2", "S3")
N_FIG1 = 400          # taille retenue pour la figure 1 : la plus favorable aux trois modeles
COQ_FIG2 = "S2"
SORTIE = RACINE / "rapport" / "figures"


def charger():
    pr = np.load(RACINE / "data" / "predictions.npz")
    doe = np.load(RACINE / "data" / "doe.npz")
    return pr, doe


def tableau(pr, doe) -> list[dict]:
    """Une ligne par (modele, N, graine, coquille) avec les cinq metriques de calibration.py."""
    lignes = []
    for m in MODELES:
        for N in TAILLES:
            for g in GRAINES:
                for c in COQ:
                    cle = f"{m}_train_N{N}_g{g}_{c}"
                    y = doe[f"test_{c}_y"]
                    met = C.metriques(y, pr[cle + "_mu"], pr[cle + "_sigma"])
                    lignes.append(dict(modele=m, N=N, graine=g, coquille=c, **met))
    return lignes


def _serie(lignes, m, cle, **filtre):
    sel = [l for l in lignes if l["modele"] == m and all(l[k] == v for k, v in filtre.items())]
    return np.array([l[cle] for l in sel])


def _sauver(fig, nom):
    SORTIE.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(SORTIE / f"{nom}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure1(lignes):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(COQ))
    for k, m in enumerate(MODELES):
        moy, bas, haut = [], [], []
        for c in COQ:
            v = _serie(lignes, m, "couverture", N=N_FIG1, coquille=c)
            moy.append(v.mean()); bas.append(v.mean() - v.min()); haut.append(v.max() - v.mean())
        ax.errorbar(x + (k - 1) * 0.18, moy, yerr=[bas, haut], fmt="o", ms=7, capsize=4,
                    color=COUL[m], label=NOMS[m])
    ax.axhline(0.95, color="k", lw=1, ls="--")
    b = C.demi_largeur_binomiale(0.95, 200)
    ax.axhspan(0.95 - b, min(1.0, 0.95 + b), color="k", alpha=0.07, lw=0)
    ax.set_xticks(x, ["$S_0$\ninterpolation", "$S_1$\n$]1 ; 1{,}25]$", "$S_2$\n$]1{,}25 ; 1{,}5]$", "$S_3$\n$]1{,}5 ; 2]$"])
    ax.set_ylabel("couverture empirique à 95 %")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Couverture par coquille, N = {N_FIG1} (point : moyenne sur 3 graines ; barre : min–max)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)
    _sauver(fig, "figure1_couverture")


def figure2(lignes):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in MODELES:
        moy, bas, haut = [], [], []
        for N in TAILLES:
            v = _serie(lignes, m, "couverture", N=N, coquille=COQ_FIG2)
            moy.append(v.mean()); bas.append(v.mean() - v.min()); haut.append(v.max() - v.mean())
        ax.errorbar(TAILLES, moy, yerr=[bas, haut], fmt="o-", ms=6, capsize=4, color=COUL[m], label=NOMS[m])
    ax.axhline(0.95, color="k", lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xticks(TAILLES, [str(N) for N in TAILLES]); ax.minorticks_off()
    ax.set_xlabel("taille du jeu d'apprentissage N"); ax.set_ylabel("couverture à 95 %")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Effet de la taille, coquille {COQ_FIG2} (moyenne et min–max sur 3 graines)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.grid(alpha=0.25)
    _sauver(fig, "figure2_taille")


def figure3(doe):
    hyp = json.loads((RACINE / "data" / "hyperparams_m1.json").read_text(encoding="utf-8"))
    L = np.array([[hyp[f"train_N400_g{g}"]["psi"][f"ell_{j}"] for j in range(1, 5)] for g in GRAINES])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[1, 1.4]))
    noms = [r"$\ell_1$" + "\n" + r"$\log_{10}k_\theta$", r"$\ell_2$" + "\n" + r"$t$",
            r"$\ell_3$" + "\n" + r"$E$", r"$\ell_4$" + "\n" + r"$m_p$"]
    a.bar(range(4), L.mean(0), color="#1d5fd6", alpha=0.85,
          yerr=[L.mean(0) - L.min(0), L.max(0) - L.mean(0)], capsize=4)
    a.set_yscale("log"); a.set_xticks(range(4), noms)
    a.set_ylabel(r"longueur de corrélation $\ell_j$ (unités de $\mathbf{u}$)")
    a.set_title("(a) M1, N = 400 : courte = sensible", fontsize=9.5); a.grid(alpha=0.25, axis="y")
    Us = np.vstack([doe[f"test_{c}_U"] for c in COQ] + [doe["train_N400_g0_U"]])
    ys = np.concatenate([doe[f"test_{c}_y"] for c in COQ] + [doe["train_N400_g0_y"]])
    S = P.vers_simulateur(Us)
    kap = np.array([B.kappa(k, t, E) for k, t, E, _ in S])
    sc = b.scatter(np.log10(kap), ys, c=S[:, 3], s=7, cmap="viridis", lw=0)
    fig.colorbar(sc, ax=b, label=r"$m_p$ (kg)")
    b.set_xlabel(r"$\log_{10}\kappa$,  $\kappa = k_\theta L / (EI)$"); b.set_ylabel(r"$f_1$ (Hz)")
    b.set_title(r"(b) la réponse contre le groupement $\kappa$ (apprentissage N = 400 et 4 coquilles)", fontsize=9.5)
    b.grid(alpha=0.25)
    fig.tight_layout()
    _sauver(fig, "figure3_structure")
    return dict(ell_moyen=L.mean(0).tolist(), ell_min=L.min(0).tolist(), ell_max=L.max(0).tolist())


def figure_l15(pr, doe, N=400):
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    d, sa, se, er = [], [], [], []
    for g in GRAINES:
        for c in COQ:
            cle = f"M2_train_N{N}_g{g}_{c}"
            d.append(doe[f"test_{c}_d"]); sa.append(np.sqrt(pr[cle + "_var_alea"]))
            se.append(np.sqrt(pr[cle + "_var_epi"])); er.append(np.abs(doe[f"test_{c}_y"] - pr[cle + "_mu"]))
    d, sa, se, er = map(np.concatenate, (d, sa, se, er))
    ax.scatter(d, se, s=3, color="#1d5fd6", alpha=0.25, lw=0)
    bords = np.array([0, 1.0, 1.25, 1.5, 2.0])
    centres = 0.5 * (bords[1:] + bords[:-1])
    med = {}
    for nom, v, col in (("aléatoire", sa, "#b86a00"), ("épistémique", se, "#1d5fd6"), ("|erreur|", er, "#e0115f")):
        med[nom] = [float(np.median(v[(d > lo) & (d <= hi)] if lo > 0 else v[d <= hi]))
                    for lo, hi in zip(bords[:-1], bords[1:])]
        ax.plot(centres, med[nom], "o-", color=col, lw=2.2, label=f"{nom} (médiane par coquille)")
    for x in (1.0, 1.25, 1.5):
        ax.axvline(x, color="0.4", ls="--", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel(r"distance au domaine $d(\mathbf{u})$"); ax.set_ylabel("Hz")
    ax.set_title(f"M2, N = {N}, 3 graines : les deux parts de l'écart-type, et l'erreur", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    _sauver(fig, "l15_parts_variance")
    return med


def figure_l16(pr, doe, N=400):
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for a, c in zip(axs, COQ):
        y = np.concatenate([doe[f"test_{c}_y"]] * len(GRAINES))
        for m in MODELES:
            mu = np.concatenate([pr[f"{m}_train_N{N}_g{g}_{c}_mu"] for g in GRAINES])
            sg = np.concatenate([pr[f"{m}_train_N{N}_g{g}_{c}_sigma"] for g in GRAINES])
            p, obs = C.diagramme_fiabilite(y, mu, sg)
            a.plot(p, obs, "o-", ms=3, color=COUL[m], label=NOMS[m])
        a.plot([0, 1], [0, 1], "k--", lw=1)
        a.set_title(f"{c}", fontsize=10); a.set_xlabel("niveau nominal"); a.grid(alpha=0.25)
        a.set_aspect("equal")
    axs[0].set_ylabel("couverture observée")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle(f"Diagrammes de fiabilité, N = {N}, 3 graines réunies (sous la diagonale : surconfiant)", fontsize=10)
    fig.tight_layout()
    _sauver(fig, "l16_fiabilite")


def main():
    pr, doe = charger()
    lignes = tableau(pr, doe)
    figure1(lignes); figure2(lignes)
    ell = figure3(doe)
    med = figure_l15(pr, doe)
    figure_l16(pr, doe)
    (RACINE / "data" / "tableau_metriques.json").write_text(
        json.dumps(dict(lignes=lignes, ell_N400=ell, medianes_l15_N400=med), indent=1), encoding="utf-8")
    print(f"{'':4}{'N':>5} {'coq':>4} {'couverture (min-max)':>24} {'rmse Hz':>9} {'nll':>8} {'largeur Hz':>11}")
    for m in MODELES:
        for N in (N_FIG1,):
            for c in COQ:
                v = _serie(lignes, m, "couverture", N=N, coquille=c)
                print(f"{m:4}{N:>5} {c:>4} {v.mean():>10.3f} ({v.min():.3f}-{v.max():.3f})"
                      f" {_serie(lignes, m, 'rmse', N=N, coquille=c).mean():>9.3f}"
                      f" {_serie(lignes, m, 'nll', N=N, coquille=c).mean():>8.2f}"
                      f" {_serie(lignes, m, 'largeur_mediane', N=N, coquille=c).mean():>11.3f}")
    print("figures ->", SORTIE)


if __name__ == "__main__":
    main()
