"""src/mlp_numpy.py (lot L12) -- calcul aller d'un perceptron multicouche, en NumPy pur.

C'est l'exercice B21 du carnet CS229, ecrit pour le reseau de M2 : 4 -> 64 -> 64 -> 2.
Ce fichier n'importe PAS PyTorch : il sert d'oracle au reseau de src/ensemble.py
(lot L5 : un oracle ne partage aucune ligne de code avec le calcul qu'il verifie).

Convention d'une couche, identique a torch.nn.Linear :
    W  de forme (n_sortie, n_entree)     -- une LIGNE par neurone
    b de forme (n_sortie,)              -- un biais par neurone
    sur un paquet X de forme (n, n_entree) :   Z = X @ W.T + b   -> (n, n_sortie)
"""
from __future__ import annotations
import math
import numpy as np

ARCHI = (4, 64, 64, 2)      # D -> N_c -> N_c -> 2 tetes (mu, log sigma^2)


def nombre_parametres(archi=ARCHI) -> int:
    """p = somme, couche par couche, de (n_entree + 1) * n_sortie : les poids, plus un biais par neurone."""
    return sum((n_in + 1) * n_out for n_in, n_out in zip(archi[:-1], archi[1:]))


def identite(Z: np.ndarray) -> np.ndarray:
    return Z


def relu(Z: np.ndarray) -> np.ndarray:
    return np.maximum(Z, 0.0)


def couche(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Une couche affine sur un paquet de lignes : (n, n_entree) -> (n, n_sortie)."""
    assert X.ndim == 2 and X.shape[1] == W.shape[1], (X.shape, W.shape)
    assert b.shape == (W.shape[0],), (b.shape, W.shape)
    return X @ W.T + b                                  # b (n_sortie,) est ajoute a chaque ligne


def aller(X: np.ndarray, couches: list, activation=np.tanh) -> np.ndarray:
    """Calcul aller complet. couches = [(W1, b1), (W2, b2), (W3, b3)].

    L'activation s'applique apres chaque couche SAUF la derniere : la sortie
    (mu, log sigma^2) doit pouvoir prendre n'importe quelle valeur reelle.
    """
    A = np.asarray(X, dtype=float)
    dernier = len(couches) - 1
    for k, (W, b) in enumerate(couches):
        Z = couche(A, W, b)
        A = activation(Z) if k < dernier else Z
    return A                                             # (n, 2)


def deux_tetes(S: np.ndarray):
    """Sortie (n, 2) -> mu (n,), log_var (n,), var (n,). var = exp(log_var) > 0 par construction."""
    assert S.ndim == 2 and S.shape[1] == 2, S.shape
    mu, log_var = S[:, 0], S[:, 1]
    return mu, log_var, np.exp(log_var)


def affine_equivalente(couches: list):
    """Si toutes les activations sont l'identite, le reseau vaut u -> W_eq u + b_eq.

    W_eq = W3 W2 W1 (2, 4) ; b_eq = W3 (W2 b1 + b2) + b3 (2,).
    """
    W_eq = np.eye(couches[0][0].shape[1])
    b_eq = np.zeros(couches[0][0].shape[1])
    for W, b in couches:
        W_eq = W @ W_eq
        b_eq = W @ b_eq + b
    return W_eq, b_eq


def aller_boucles(X, couches, activation=math.tanh) -> list:
    """La version naive : exemple par exemple, neurone par neurone, somme par somme.

    Aucune operation matricielle. Sert d'oracle a `aller` (meme resultat, autre chemin)
    et a la mesure de temps du paragraphe 0.1 du cours. A ne jamais utiliser pour calculer.
    """
    sorties = []
    dernier = len(couches) - 1
    for x in X:                                          # un exemple a la fois
        a = [float(v) for v in x]
        for k, (W, b) in enumerate(couches):
            z = []
            for q in range(W.shape[0]):                  # un neurone a la fois
                s = float(b[q])
                for j in range(W.shape[1]):              # une entree a la fois
                    s += float(W[q, j]) * a[j]
                z.append(s)
            a = [activation(v) for v in z] if k < dernier else z
        sorties.append(a)
    return sorties
