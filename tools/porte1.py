"""Porte du 1er decembre, en une commande : python tools/porte1.py

Repond aux trois criteres de la spec, et dit franchement lequel ne peut pas
etre automatise.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
OK, KO, NA = "[ OK ]", "[ KO ]", "[ A FAIRE ]"
bilan = []


def ligne(etat, titre, detail=""):
    bilan.append((etat, titre, detail))
    print(f"{etat:11s} {titre}" + (f"\n            {detail}" if detail else ""))


def pytest_sur(fichier):
    r = subprocess.run([sys.executable, "-m", "pytest", f"tests/{fichier}", "-q"],
                       cwd=RACINE, capture_output=True, text=True)
    derniere = [l for l in r.stdout.strip().split("\n") if l.strip()][-1]
    return r.returncode == 0, derniere


print("=" * 72)
print("PORTE DU 1er DECEMBRE — metamodele-uq-poutre")
print("=" * 72)

# ---- critere 1 : les trois verifications du simulateur en tests automatises
print("\nCRITERE 1 — les trois verifications du simulateur passent en tests automatises")
ok, res = pytest_sur("test_fem.py")
ligne(OK if ok else KO, "pytest tests/test_fem.py", res)
fig = RACINE / "rapport/figures/convergence.png"
if not fig.exists():
    try:
        from verification import figure_convergence
        figure_convergence(str(fig))
    except Exception as e:
        ligne(KO, "figure de convergence", str(e)[:120])
ligne(OK if fig.exists() else KO, "figure de convergence pour le rapport",
      f"{fig.relative_to(RACINE)}" if fig.exists() else "absente")

try:
    from verification import (etude_convergence, controle_limite_basse, racine_console,
                              racine_appui_libre, controle_croise_des_references)
    conv = etude_convergence()
    e20 = [l for l in conv["lignes"] if l["n_e"] == 20][0]["ecart_relatif"]
    lb = controle_limite_basse()
    ligne(OK, "ecarts mesures, a annoncer dans le rapport",
          f"analytique a ne=20 : {e20:.2e} relatif · corps rigide f1/f2 : {lb['rapport']:.2e} · "
          f"mode elastique : {lb['ecart_relatif_f2']:.2e}")
    cc = controle_croise_des_references()
    pire = max(v["ecart_relatif"] for v in cc.values())
    ligne(OK if pire < 1e-12 else KO, "controle croise : references de beam_fem contre brentq",
          f"ecart relatif maximal {pire:.1e} — l'oracle ne partage aucune ligne avec le calcul")
    ligne(OK, "constantes recalculees et non recopiees",
          f"beta1L console = {racine_console():.10f} · appui-libre = {racine_appui_libre():.10f}")
except Exception as e:
    ligne(KO, "etude de convergence", str(e)[:160])

# ---- critere 2 : le jeu de donnees complet est genere et sur disque
print("\nCRITERE 2 — le jeu de donnees complet est genere et sur disque")
ok, res = pytest_sur("test_doe.py")
ligne(OK if ok else KO, "pytest tests/test_doe.py", res)

npz = RACINE / "data/doe.npz"
meta = RACINE / "data/doe_meta.json"
if not npz.exists():
    print("            generation en cours...")
    t0 = time.time()
    from doe import construire, evaluer, sauver
    jeux, m = construire()
    res_ = evaluer(jeux)
    sauver(res_, m, dossier=str(RACINE / "data"))
    print(f"            genere en {time.time()-t0:.1f} s")
if npz.exists():
    import numpy as np
    z = np.load(npz)
    nU = [k for k in z.files if k.endswith("_U")]
    total = sum(len(z[k]) for k in nU)
    ligne(OK if total == 3050 else KO, "effectifs sur disque",
          f"{total} points en {len(nU)} jeux · {npz.stat().st_size/1024:.0f} kio")
    ligne(OK if all(f"{k[:-2]}_d" in z.files for k in nU) else KO,
          "la distance d est stockee point par point")
else:
    ligne(KO, "data/doe.npz", "absent")
if meta.exists():
    import json as _j
    _m = _j.load(open(meta, encoding="utf-8"))
    ligne(OK if _m.get("mode") == "rejet" else KO, "schema de generation",
          f'mode = {_m.get("mode")!r}' + ("" if _m.get("mode") == "rejet"
          else "  <-- jeu perime : la projection deplace d pour 1 point sur 8"))
ligne(OK if meta.exists() else KO, "metadonnees (graine, taille, coquille, taux de rejet)",
      str(meta.relative_to(RACINE)) if meta.exists() else "absentes")

# ---- critere 3 : les deux identites matricielles
print("\nCRITERE 3 — les deux identites matricielles redérivées sans notes")
ok, res = pytest_sur("test_identities.py")
ligne(OK if ok else KO, "pytest tests/test_identities.py (moitie numerique)", res)
ligne(NA, "redérivation a voix haute, sans notes",
      "non automatisable. Trois lignes chacune, et dire quelle hypothese sur A est utilisee.")

# ---- synthese
print("\n" + "=" * 72)
n_ko = sum(1 for e, _, _ in bilan if e == KO)
n_na = sum(1 for e, _, _ in bilan if e == NA)
print(f"{len(bilan)-n_ko-n_na} au vert · {n_ko} au rouge · {n_na} a faire a la main")
if n_ko:
    print("\nPORTE NON FRANCHIE. Coupe prevue par la spec : si les identites ne passent pas,")
    print("les 3 h de la section theorique y sont consacrees et celle-ci sort du livrable.")
else:
    print("\nPartie automatisable de la porte : franchie. Reste la redérivation a voix haute.")
print("=" * 72)
sys.exit(1 if n_ko else 0)
