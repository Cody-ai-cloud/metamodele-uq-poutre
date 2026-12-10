"""tools/l13_figures.py (lot L13) -- refaire les deux schemas du cours a partir du JSON de l13_chiffres.py.

Lancer :  python tools/l13_figures.py l13_chiffres.json
"""
import json, sys
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "l13_chiffres.json", encoding="utf-8"))

# 1. erreur relative du controle en fonction du pas h (echelles log-log)
h, err = R["balayage"]["h"], R["balayage"]["err"]
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(h, err, "o-", label="erreur relative globale")
ax.axhline(1e-6, ls="--", color="tab:orange", label="seuil 1e-6")
ax.axvline(1e-5, ls=":", color="gray", label="h retenu")
ax.set_xlabel("pas h"); ax.set_ylabel("erreur relative"); ax.legend(); ax.grid(True, which="both", alpha=.3)
fig.tight_layout(); fig.savefig("l13_pas.png", dpi=150)

# 2. cout d'un gradient complet, en nombre de calculs aller (echelle log)
t = R["temps"]
noms = ["aller seul", "retropropagation\n(aller + retour)", "differences finies\ncentrees", "mode direct\n(une passe par poids)"]
vals = [1.0, t["retour_sur_aller"], t["df_sur_aller"], t["direct_sur_aller"]]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.barh(noms, vals); ax.set_xscale("log"); ax.invert_yaxis()
ax.set_xlabel("temps / temps d'un calcul aller")
for y, v in enumerate(vals):
    ax.text(v * 1.15, y, f"{v:,.1f}".replace(",", " "), va="center")
fig.tight_layout(); fig.savefig("l13_couts.png", dpi=150)
print("ecrit : l13_pas.png, l13_couts.png")
