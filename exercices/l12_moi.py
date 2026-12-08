"""exercices/l12_moi.py -- etape (e) du lot L12 : a toi de reecrire ces trois fonctions.

Regles du jeu :
  - documentation NumPy et PyTorch ouvertes, mais PAS src/mlp_numpy.py ni src/ensemble.py ;
  - remplace chaque `raise NotImplementedError` par ton code ;
  - verifie avec :  python -m pytest -q exercices
    (ce dossier n'est pas dans la suite normale : `python -m pytest -q` reste a 122 tests).

Notations du cours : poids W de forme (n_sortie, n_entree), une ligne par neurone ;
biais b de forme (n_sortie,) ; un paquet X a un point par ligne, forme (n, n_entree).
"""
import numpy as np
import torch
from torch import nn


def couche(X, W, b):
    """Une couche affine sur un paquet : (n, n_entree) -> (n, n_sortie).

    A faire :
      1. deux assert de forme : X a 2 dimensions et autant de colonnes que W ;
         b a la forme (n_sortie,), c'est-a-dire (W.shape[0],) ;
      2. renvoyer la forme en paquet de N4 : Z = X W^T + b (le biais recopie sur chaque ligne).
    """
    raise NotImplementedError("couche : a ecrire")


def aller(X, couches, activation=np.tanh):
    """Calcul aller complet. couches = [(W1, b1), (W2, b2), (W3, b3)].

    A faire : partir de A = X (en float), puis pour chaque couche k :
      Z = couche(A, W, b) ;
      A = activation(Z) pour toutes les couches SAUF la derniere, ou A = Z.
    Renvoyer A, de forme (n, 2) pour le reseau de M2.
    Indice : enumerate(couches) donne le numero k de la couche.
    """
    raise NotImplementedError("aller : a ecrire")


def creer_membre(graine, archi=(4, 64, 64, 2)):
    """Le reseau de M2 en PyTorch : Linear -> Tanh -> Linear -> Tanh -> Linear, en float64.

    A faire :
      1. assert que la graine est un int, puis torch.manual_seed(graine) ;
      2. construire la liste des modules : un nn.Linear(n_in, n_out) par couple d'archi
         consecutif, suivi d'un nn.Tanh() sauf apres le dernier ;
      3. renvoyer nn.Sequential(*modules).to(torch.float64).
    Indice : zip(archi[:-1], archi[1:]) donne les couples (4, 64), (64, 64), (64, 2).
    """
    raise NotImplementedError("creer_membre : a ecrire")
