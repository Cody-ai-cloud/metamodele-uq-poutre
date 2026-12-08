"""src/ensemble.py -- M2, deep ensemble.

Lot L12 : l'architecture d'UN membre et son calcul aller.
    lot L14 : perte (log-vraisemblance negative gaussienne) et boucle d'entrainement ;
    lot L15 : agregation des 5 membres et decomposition de la variance.

Un membre : 4 -> 64 -> 64 -> 2, tanh dans les deux couches cachees, sortie lineaire
a deux tetes (mu, log sigma^2) -- spec, section 4, M2.
Notations (registre notations.md, decisions des 6 et 8 dec.) : poids W, biais b, pre-activation Z,
couche entre crochets [k], largeur q = 64 ; "Weights" = tous les W et b d'un membre (la spec ecrit phi) ;
NM = nombre de membres (la spec ecrit M).
Calcul en float64 : c'est le seul moyen de GARANTIR le seuil 1e-6 du carnet (en float32 la borne
d'arrondi vaut 1,2e-5 ; le seuil n'y tient que par chance). Tests d'egalite a 1e-12.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ARCHI = (4, 64, 64, 2)
DTYPE = torch.float64
NM = 5          # nombre de membres de l'ensemble (lot L15)


def creer_membre(graine: int, archi=ARCHI, activation=nn.Tanh, dtype=DTYPE) -> nn.Sequential:
    """Un reseau Lineaire -> activation -> ... -> Lineaire, initialise par la graine.

    La graine est un entier litteral (jamais hash() d'une chaine : lot L6).
    Pas d'activation apres la derniere couche lineaire.
    """
    assert isinstance(graine, int), "la graine doit etre un entier"
    torch.manual_seed(graine)
    modules = []
    n_couches = len(archi) - 1
    for k, (n_in, n_out) in enumerate(zip(archi[:-1], archi[1:])):
        modules.append(nn.Linear(n_in, n_out))
        if k < n_couches - 1:
            modules.append(activation())
    return nn.Sequential(*modules).to(dtype)


def nombre_parametres(membre: nn.Module) -> int:
    return sum(p.numel() for p in membre.parameters())


def poids_numpy(membre: nn.Sequential) -> list:
    """[(W, b), ...] en numpy float64, dans l'ordre des couches. W a la forme (n_sortie, n_entree)."""
    return [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
            for m in membre if isinstance(m, nn.Linear)]


def predire(membre: nn.Sequential, U: np.ndarray):
    """U (n, 4) numpy -> mu (n,), log_var (n,) numpy. Sans graphe de calcul (pas d'entrainement ici)."""
    p = next(membre.parameters())
    X = torch.as_tensor(np.asarray(U), dtype=p.dtype)
    assert X.ndim == 2 and X.shape[1] == membre[0].in_features, tuple(X.shape)
    with torch.no_grad():
        S = membre(X)
    S = S.numpy()
    return S[:, 0].copy(), S[:, 1].copy()


def paquets(U: np.ndarray, y: np.ndarray, taille: int, graine: int, melanger: bool = True) -> DataLoader:
    """Decoupe (U, y) en paquets (mini-batches) de `taille` lignes, dans un ordre tire a chaque epoque.

    Une epoque = un passage sur les N exemples ; elle compte ceil(N / taille) paquets,
    le dernier etant plus petit si taille ne divise pas N (drop_last=False : on ne jette rien).
    """
    assert U.ndim == 2 and y.ndim == 1 and U.shape[0] == y.shape[0], (U.shape, y.shape)
    jeu = TensorDataset(torch.as_tensor(U, dtype=DTYPE), torch.as_tensor(y, dtype=DTYPE))
    g = torch.Generator().manual_seed(graine)
    return DataLoader(jeu, batch_size=taille, shuffle=melanger, generator=g, drop_last=False)
