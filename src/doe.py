"""src/doe.py — Plan d'experience emboite pour le metamodele a incertitude calibree.

Convention : u in R^4 normalise, u_j = (p_j - c_j)/h_j, avec les grandeurs de la
spec [log10 k_theta, t (mm), E (GPa), m_p (kg)].

La distance au domaine d'apprentissage d(u) = ||u||_inf est POSEE avant le
tirage, jamais calculee apres coup. L'admissibilite physique est traitee par
REJET et non par projection : projeter deplacerait d, et par symetrie c'est
exactement un point sur huit des coquilles exterieures qui changerait de
coquille (lot L6, section 7).

Interface du simulateur : beam_fem.f1_batch attend (N, 4) en
[k_theta (N.m/rad), t (m), E (Pa), m_p (kg)]. La conversion est dans
vers_simulateur() et nulle part ailleurs.
"""
from __future__ import annotations
import json
import numpy as np

D = 4
NOMS_SPEC = ("log10_k_theta", "t_mm", "E_GPa", "m_p_kg")
CENTRE = np.array([2.5, 3.0, 71.0, 0.10])
DEMI = np.array([2.5, 1.0, 3.0, 0.10])
RAYONS = (0.0, 1.0, 1.25, 1.5, 2.0)
COQ = ("S0", "S1", "S2", "S3")
LAM_MAX = RAYONS[-1]
MODE = "rejet"
N_E = 20

# contraintes physiques -> seuils sur u. Seule m_p >= 0 est active pour lambda <= 2 :
# t >= 1 mm donne u_2 >= -2, exactement saturee au coin ; E > 0 donne u_3 > -23,67.
U_MIN = np.array([-np.inf,
                  (1.0 - CENTRE[1]) / DEMI[1],
                  (0.0 - CENTRE[2]) / DEMI[2],
                  (0.0 - CENTRE[3]) / DEMI[3]])


def vers_physique(U: np.ndarray) -> np.ndarray:
    """(n,4) normalise -> (n,4) dans les unites de la spec : log10 k, t (mm), E (GPa), m_p (kg)."""
    return CENTRE + DEMI * np.asarray(U, float)


def vers_normalise(P: np.ndarray) -> np.ndarray:
    return (np.asarray(P, float) - CENTRE) / DEMI


def vers_simulateur(U: np.ndarray) -> np.ndarray:
    """(n,4) normalise -> (n,4) pour beam_fem : [k_theta (N.m/rad), t (m), E (Pa), m_p (kg)].

    Le SEUL endroit du projet ou l'on convertit vers les unites du simulateur.
    """
    P = vers_physique(U)
    return np.column_stack([10.0 ** P[:, 0], P[:, 1] * 1e-3, P[:, 2] * 1e9, P[:, 3]])


def distance(U: np.ndarray) -> np.ndarray:
    """d(u) = ||u||_inf, shape (n,)."""
    return np.max(np.abs(np.asarray(U, float)), axis=1)


def admissible(U: np.ndarray) -> np.ndarray:
    return np.all(np.asarray(U, float) >= U_MIN, axis=1)


def lhs(n: int, graine: int, dim: int = D) -> np.ndarray:
    """Hypercube latin sur [-1,1]^dim : une permutation par axe, un point par strate.

    La graine est un entier litteral. Jamais hash() d'une chaine : hash() est
    sale par processus et le plan ne serait pas reproductible (lot L6, piege 10).
    """
    rng = np.random.default_rng(graine)
    U = np.empty((n, dim))
    for j in range(dim):
        U[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return 2.0 * U - 1.0


def coquille(k: int, n: int, graine: int, bloc: int = 20_000):
    """n points uniformes sur {r_k < ||u||_inf <= r_{k+1}} ET admissibles, par rejet."""
    a, b = RAYONS[k], RAYONS[k + 1]
    rng = np.random.default_rng(graine)
    gardes, tires, hors_adm = [], 0, 0
    while sum(len(g) for g in gardes) < n:
        C = rng.uniform(-LAM_MAX, LAM_MAX, (bloc, D))
        tires += bloc
        ok = admissible(C)
        hors_adm += int((~ok).sum())
        C = C[ok]
        d = distance(C)
        gardes.append(C[(d > a) & (d <= b)])
    X = np.vstack(gardes)[:n]
    d = distance(X)
    return X, dict(coquille=COQ[k], n=n, borne_basse=a, borne_haute=b, mode=MODE,
                   tires=tires, taux_rejet_admissibilite=hors_adm / tires,
                   d_min=float(d.min()), d_max=float(d.max()), d_moy=float(d.mean()),
                   u4_moy=float(X[:, 3].mean()),
                   m_p_moy_kg=float(vers_physique(X)[:, 3].mean()))


def construire(tailles=(50, 100, 200, 400), graines=(0, 1, 2), n_test=200):
    jeux, meta = {}, {"mode": MODE, "n_e": N_E, "apprentissage": [], "test": []}
    for N in tailles:
        for s in graines:
            U = lhs(N, graine=1000 * N + s)
            jeux[f"train_N{N}_g{s}"] = U
            meta["apprentissage"].append(dict(jeu=f"N{N}_g{s}", N=N, graine=s,
                                              graine_lhs=1000 * N + s,
                                              d_max=float(distance(U).max())))
    for k in range(len(COQ)):
        X, info = coquille(k, n_test, graine=5000 + k)
        jeux[f"test_{COQ[k]}"] = X
        meta["test"].append(info)
    meta["n_total"] = int(sum(len(v) for v in jeux.values()))
    return jeux, meta


def evaluer(jeux, n_e: int = N_E):
    """Evalue le simulateur sur chaque jeu. Renvoie {nom: (U, y)}, y en Hz."""
    from beam_fem import f1_batch
    return {nom: (U, f1_batch(vers_simulateur(U), n_e=n_e)) for nom, U in jeux.items()}


def sauver(resultats, meta, dossier="data"):
    """doe.npz (rechargeable en une ligne), doe_meta.json, et deux CSV lisibles."""
    import os
    os.makedirs(dossier, exist_ok=True)
    cols = {}
    for nom, (U, y) in resultats.items():
        cols[f"{nom}_U"] = U
        cols[f"{nom}_y"] = y
        cols[f"{nom}_d"] = distance(U)
    np.savez_compressed(os.path.join(dossier, "doe.npz"), **cols)

    entete = "jeu,graine,N,coquille," + ",".join(NOMS_SPEC) + ",d,f1_Hz"
    for fichier, prefixe in (("apprentissage.csv", "train_"), ("test.csv", "test_")):
        lignes = [entete]
        for nom, (U, y) in sorted(resultats.items()):
            if not nom.startswith(prefixe):
                continue
            P, d = vers_physique(U), distance(U)
            if prefixe == "train_":
                _, Npart, gpart = nom.split("_")
                etiq, N, g, coq = nom, int(Npart[1:]), int(gpart[1:]), ""
            else:
                etiq, N, g, coq = nom, 0, 0, nom.split("_")[1]
            for i in range(len(U)):
                lignes.append(f"{etiq},{g},{N},{coq}," +
                              ",".join(f"{v:.10g}" for v in P[i]) +
                              f",{d[i]:.10g},{y[i]:.10g}")
        with open(os.path.join(dossier, fichier), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lignes) + "\n")

    with open(os.path.join(dossier, "doe_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    import sys, time
    sys.path.insert(0, "src")
    t0 = time.time(); jeux, meta = construire(); t1 = time.time()
    res = evaluer(jeux); t2 = time.time()
    meta["t_plan_s"], meta["t_eval_s"] = t1 - t0, t2 - t1
    sauver(res, meta)
    print(json.dumps(meta, indent=1, ensure_ascii=False))
