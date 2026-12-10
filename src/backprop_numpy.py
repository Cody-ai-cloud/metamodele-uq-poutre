"""src/backprop_numpy.py (lot L13) -- retropropagation d'un perceptron multicouche, en NumPy pur.

C'est l'exercice B22 du carnet CS229 (notes §7.4-7.5), ecrit pour le reseau de M2 : 4 -> 64 -> 64 -> 2.
Ce fichier n'importe PAS PyTorch. Il a deux oracles, qui ne partagent aucune ligne avec lui :
    - les differences finies centrees, qui n'appellent que mlp_numpy.aller (calcul aller seul) ;
    - torch.autograd, sur le meme reseau construit par ensemble.creer_membre (tests).

Conventions (identiques a mlp_numpy.py et a torch.nn.Linear) :
    un paquet = un point par LIGNE : X de forme (N, n_entree)
    W de forme (n_sortie, n_entree), b de forme (n_sortie,)
    Z = X @ W.T + b                     -> (N, n_sortie)
CS229 §7.5 range les exemples en COLONNES (Z = W X + b) : nos formules sont ses formules transposees.

Notation du cours L13 (registre notations.md) : u^[k] = l'entree du niveau k+1, ce qui ENTRE dans la
couche k+1 (u^[0] = les points X ; u^[k] = tanh(Z^[k]) pour une couche cachee). La perte s'appelle J.
"""
from __future__ import annotations
import numpy as np

from mlp_numpy import couche, aller


# ---------------------------------------------------------------- 1. l'aller qui garde ses calculs
def aller_memo(X: np.ndarray, couches: list):
    """Calcul aller qui STOCKE ce dont le retour aura besoin.

    Renvoie S (N, n_sortie) et memo = [u^[0], u^[1], ..., u^[r-1]] : l'entree de chaque couche.
    On ne garde pas Z : pour tanh, la pente se lit sur la sortie, tanh'(Z) = 1 - u^2.
    """
    A = np.asarray(X, dtype=float)
    memo = []
    dernier = len(couches) - 1
    for k, (W, b) in enumerate(couches):
        memo.append(A)                                   # entree de la couche k+1 : il faudra A.T @ dZ
        Z = couche(A, W, b)
        A = np.tanh(Z) if k < dernier else Z
    return A, memo


# ---------------------------------------------------------------- 2. les fonctions de retour (backward)
def retour_lineaire(dZ: np.ndarray, u_in: np.ndarray, W: np.ndarray):
    """Retour a travers Z = u_in @ W.T + b, pour tout un paquet.

    dZ   (N, n_sortie) : dJ/dZ, recu de la couche du dessus
    renvoie dW (n_sortie, n_entree) = dZ.T @ u_in      -- CS229 (7.69), transposee, sommee sur le paquet
            db (n_sortie,)          = somme des lignes de dZ   -- CS229 (7.70), sommee sur le paquet
            du (N, n_entree)        = dZ @ W           -- CS229 (7.67), transposee
    """
    assert dZ.shape == (u_in.shape[0], W.shape[0]), (dZ.shape, u_in.shape, W.shape)
    dW = dZ.T @ u_in
    db = dZ.sum(axis=0)
    du = dZ @ W
    assert dW.shape == W.shape and du.shape == u_in.shape
    return dW, db, du


def retour_tanh(du: np.ndarray, u_sortie: np.ndarray) -> np.ndarray:
    """Retour a travers u_sortie = tanh(Z), case par case : dJ/dZ = dJ/du * (1 - u_sortie^2). CS229 (7.73)."""
    assert du.shape == u_sortie.shape
    return du * (1.0 - u_sortie ** 2)


def retour(dS: np.ndarray, couches: list, memo: list) -> list:
    """Retropropagation complete (CS229, Algorithm 3, en lignes).

    dS = dJ/dS (N, n_sortie), donne par la perte. Renvoie [(dW1, db1), (dW2, db2), ...] dans l'ordre des couches.
    """
    grads = [None] * len(couches)
    dZ = dS                                              # la derniere couche n'a pas d'activation
    for k in range(len(couches) - 1, -1, -1):            # de la sortie vers l'entree
        W, _ = couches[k]
        dW, db, du = retour_lineaire(dZ, memo[k], W)
        grads[k] = (dW, db)
        if k > 0:                                        # inutile de redescendre sous la couche 1
            dZ = retour_tanh(du, memo[k])                # memo[k] = u^[k] = tanh(Z^[k])
    return grads


# ---------------------------------------------------------------- 3. une perte scalaire, pour tester
def perte_quadratique(S: np.ndarray, Cible: np.ndarray):
    """J = 1/(2N) * somme des carres de S - Cible ; renvoie J et dJ/dS = (S - Cible) / N.

    Perte de TEST : la vraie perte de M2 (log-vraisemblance negative gaussienne) arrive au lot L14,
    et seule cette fonction changera ; tout le reste du retour est identique.
    """
    assert S.shape == Cible.shape
    N = S.shape[0]
    E = S - Cible
    return 0.5 * float(np.sum(E ** 2)) / N, E / N


def perte_et_gradient(X, Cible, couches):
    S, memo = aller_memo(X, couches)
    J, dS = perte_quadratique(S, Cible)
    return J, retour(dS, couches, memo)


# ---------------------------------------------------------------- 4. tous les poids dans un seul vecteur
def aplatir(couches: list) -> np.ndarray:
    """[(W1, b1), ...] -> un vecteur de p nombres (ordre : W1 ligne par ligne, b1, W2, b2, ...)."""
    return np.concatenate([np.concatenate([W.ravel(), b.ravel()]) for W, b in couches])


def deplier(v: np.ndarray, modele: list) -> list:
    """Inverse d'aplatir, sur les formes de `modele`."""
    out, i = [], 0
    for W, b in modele:
        nW, nb = W.size, b.size
        out.append((v[i:i + nW].reshape(W.shape), v[i + nW:i + nW + nb].copy()))
        i += nW + nb
    assert i == v.size
    return out


# ---------------------------------------------------------------- 5. le contrat : differences finies centrees
def gradient_df(X, Cible, couches, h=1e-5) -> np.ndarray:
    """g_j^DF = (J(w + h e_j) - J(w - h e_j)) / (2h) pour chacun des p poids : 2p calculs aller.

    N'appelle que mlp_numpy.aller : aucune ligne de la retropropagation.
    """
    w = aplatir(couches)
    g = np.empty_like(w)
    for j in range(w.size):
        wp = w.copy(); wp[j] += h
        wm = w.copy(); wm[j] -= h
        Jp = perte_quadratique(aller(X, deplier(wp, couches)), Cible)[0]
        Jm = perte_quadratique(aller(X, deplier(wm, couches)), Cible)[0]
        g[j] = (Jp - Jm) / (2.0 * h)
    return g


def erreur_relative_globale(g_an: np.ndarray, g_df: np.ndarray) -> float:
    """||g_an - g_df|| / max(||g_an||, ||g_df||) : le critere du lot (seuil 1e-6)."""
    return float(np.linalg.norm(g_an - g_df) / max(np.linalg.norm(g_an), np.linalg.norm(g_df)))


def erreur_relative_composantes(g_an: np.ndarray, g_df: np.ndarray, plancher: float) -> np.ndarray:
    """|g_an - g_df| / max(|g_an|, |g_df|, plancher), composante par composante (critere du lot L10).

    Le plancher evite de diviser par une pente quasi nulle : avec 4 610 poids, certaines le sont.
    """
    return np.abs(g_an - g_df) / np.maximum(np.maximum(np.abs(g_an), np.abs(g_df)), plancher)
