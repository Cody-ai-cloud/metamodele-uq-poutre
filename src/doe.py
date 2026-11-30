"""Plan d'experience emboite pour le metamodele a incertitude calibree.

Convention : u in R^4 normalise, u_j = (p_j - c_j)/h_j.
La distance au domaine d'apprentissage d(u) = ||u||_inf est POSEE avant le
tirage, jamais calculee apres coup. L'admissibilite physique est traitee par
REJET et non par projection, parce que projeter deplace d et detruit
l'appartenance a la coquille (voir rapport, section plan d'experience).
"""
from __future__ import annotations
import json
import numpy as np

D = 4
NOMS    = ("log10_k_theta", "t_mm", "E_GPa", "m_p_kg")
CENTRE  = np.array([2.5, 3.0, 71.0, 0.10])
DEMI    = np.array([2.5, 1.0,  3.0, 0.10])
RAYONS  = (0.0, 1.0, 1.25, 1.5, 2.0)          # bornes des coquilles
COQ     = ("S0", "S1", "S2", "S3")
LAM_MAX = RAYONS[-1]
# contraintes physiques -> seuils sur u ; seule m_p >= 0 est active pour lambda <= 2
U_MIN   = np.array([-np.inf, (1.0 - CENTRE[1]) / DEMI[1],      # t >= 1 mm  -> u2 >= -2
                    (0.0 - CENTRE[2]) / DEMI[2],               # E > 0      -> u3 > -23.67
                    (0.0 - CENTRE[3]) / DEMI[3]])              # m_p >= 0   -> u4 >= -1


def vers_physique(U: np.ndarray) -> np.ndarray:
    """(n,4) normalise -> (n,4) physique : log10 k_theta, t (mm), E (GPa), m_p (kg)."""
    return CENTRE + DEMI * np.asarray(U, float)


def vers_normalise(P: np.ndarray) -> np.ndarray:
    return (np.asarray(P, float) - CENTRE) / DEMI


def distance(U: np.ndarray) -> np.ndarray:
    """d(u) = ||u||_inf, shape (n,)."""
    return np.max(np.abs(np.asarray(U, float)), axis=1)


def admissible(U: np.ndarray) -> np.ndarray:
    return np.all(np.asarray(U, float) >= U_MIN, axis=1)


def lhs(n: int, graine: int, dim: int = D) -> np.ndarray:
    """Hypercube latin sur [-1,1]^dim : une permutation par axe, un point par strate."""
    rng = np.random.default_rng(graine)
    U = np.empty((n, dim))
    for j in range(dim):
        U[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return 2.0 * U - 1.0


def coquille(k: int, n: int, graine: int, bloc: int = 20_000):
    """n points uniformes sur {r_k < ||u||_inf <= r_{k+1}} et admissibles, par rejet."""
    a, b = RAYONS[k], RAYONS[k + 1]
    rng = np.random.default_rng(graine)
    gardes, tires, hors_adm = [], 0, 0
    while sum(len(g) for g in gardes) < n:
        C = rng.uniform(-LAM_MAX, LAM_MAX, (bloc, D)); tires += bloc
        ok = admissible(C); hors_adm += int((~ok).sum()); C = C[ok]
        d = distance(C)
        gardes.append(C[(d > a) & (d <= b)])
    X = np.vstack(gardes)[:n]
    return X, dict(coquille=COQ[k], n=n, tires=tires,
                   taux_rejet_admissibilite=hors_adm / tires,
                   d_min=float(distance(X).min()), d_max=float(distance(X).max()),
                   d_moy=float(distance(X).mean()),
                   u4_moy=float(X[:, 3].mean()))


def construire(tailles=(50, 100, 200, 400), graines=(0, 1, 2), n_test=200):
    jeux, meta = {}, {"apprentissage": [], "test": []}
    for N in tailles:
        for s in graines:
            U = lhs(N, graine=1000 * N + s)
            jeux[f"train_N{N}_g{s}"] = U
            meta["apprentissage"].append(dict(N=N, graine=s, d_max=float(distance(U).max())))
    for k in range(4):
        X, info = coquille(k, n_test, graine=5000 + k)
        jeux[f"test_{COQ[k]}"] = X
        meta["test"].append(info)
    meta["n_total"] = int(sum(len(v) for v in jeux.values()))
    return jeux, meta


def evaluer(jeux, f1, ne=20):
    """f1(E_Pa, t_mm, k_theta, m_p) -> Hz. Renvoie {nom: (U, y)}."""
    out = {}
    for nom, U in jeux.items():
        P = vers_physique(U)
        y = np.array([f1(p[2] * 1e9, p[1], 10.0 ** p[0], p[3], ne=ne) for p in P])
        out[nom] = (U, y)
    return out


def sauver(resultats, meta, dossier="data"):
    import os
    os.makedirs(dossier, exist_ok=True)
    cols = {}
    for nom, (U, y) in resultats.items():
        cols[f"{nom}_U"] = U
        cols[f"{nom}_y"] = y
        cols[f"{nom}_d"] = distance(U)
    np.savez_compressed(f"{dossier}/doe.npz", **cols)
    with open(f"{dossier}/doe_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    import sys, time
    sys.path.insert(0, "src")
    from beam_fem import f1
    t0 = time.time(); jeux, meta = construire(); t1 = time.time()
    res = evaluer(jeux, f1); t2 = time.time()
    sauver(res, meta)
    meta["t_plan_s"] = t1 - t0; meta["t_eval_s"] = t2 - t1
    print(json.dumps(meta, indent=1))
