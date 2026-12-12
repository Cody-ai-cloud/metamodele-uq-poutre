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
import copy
import math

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


# =====================================================================================
# Lot L14 : perte NLL gaussienne ecrite a la main, et premiere boucle d'entrainement.
# Notations de la page L14 : J^(i) perte d'un point, J moyenne sur un paquet, eta = log sigma^2
# (la tete 2, variable log_var), lr taux d'apprentissage, N_b taille de paquet, tau numero de pas.
# =====================================================================================


def nll_gaussienne(mu: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """J^(i) = 1/2 log sigma^2 + (y - mu)^2 / (2 sigma^2), point par point -> forme (N_b,).

    Ecrite a la main (etape c du lot), SANS torch.nn.GaussianNLLLoss : celle-ci sert d'oracle
    dans tests/test_entrainement.py. La constante 1/2 log(2 pi) est omise : elle ne change ni
    le gradient ni le minimum (elle sera remise au lot L16 pour la NLL rapportee).
    On divise par sigma^2 en multipliant par exp(-log_var) : aucune division par un nombre
    qui pourrait valoir 0, et log sigma^2 n'est jamais recalcule a partir de sigma^2.
    """
    assert mu.shape == log_var.shape == y.shape and mu.ndim == 1, (mu.shape, log_var.shape, y.shape)
    return 0.5 * log_var + 0.5 * (y - mu) ** 2 * torch.exp(-log_var)


def centrer_reduire(y: np.ndarray):
    """Renvoie (y_tilde, y_bar, sigma_y) : y_tilde = (y - y_bar) / sigma_y, sans dimension.

    y_bar et sigma_y sont estimes sur les points d'APPRENTISSAGE seulement, puis appliques
    tels quels a la validation et au test (sinon le test fuit dans l'apprentissage).
    """
    y = np.asarray(y, dtype=float)
    y_bar, sigma_y = float(y.mean()), float(y.std())
    assert sigma_y > 0.0
    return (y - y_bar) / sigma_y, y_bar, sigma_y


def separer_validation(U: np.ndarray, y: np.ndarray, part: float = 0.2, graine: int = 0):
    """Tire au hasard une part des points pour la validation (arret anticipe). Graine entiere."""
    n = len(y)
    perm = np.random.default_rng(graine).permutation(n)
    n_val = int(round(part * n))
    iv, ia = perm[:n_val], perm[n_val:]
    return U[ia], y[ia], U[iv], y[iv]


def perte_moyenne(membre: nn.Sequential, X: torch.Tensor, t: torch.Tensor) -> float:
    """J moyenne sur un jeu entier, sans graphe de calcul (mesure, pas d'apprentissage)."""
    with torch.no_grad():
        S = membre(X)
        return float(nll_gaussienne(S[:, 0], S[:, 1], t).mean())


def entrainer(membre: nn.Sequential, U_app, t_app, U_val, t_val, *, lr: float = 1e-3,
              taille: int = 32, n_epoques: int = 3000, patience: int = 200, graine: int = 0,
              oublier_zero_grad: bool = False):
    """Boucle d'entrainement d'UN membre, sur des cibles deja centrees-reduites.

    Une epoque = un passage sur les N points d'apprentissage, en ceil(N / taille) pas.
    Un pas = les cinq lignes : zero_grad, aller, perte, backward, step.
    Arret anticipe : on garde les poids de la meilleure perte de validation, et on s'arrete
    apres `patience` epoques sans amelioration.
    Renvoie un dict : historiques des pertes (une valeur par epoque, mesuree en fin d'epoque
    sur TOUT le jeu), epoque retenue, nombre de pas, et le drapeau `diverge`.
    """
    # --- assertions de formes a l'entree de la boucle (spec, section 4 ; point L14-4)
    D_in = membre[0].in_features
    assert U_app.ndim == 2 and U_app.shape[1] == D_in, U_app.shape
    assert t_app.ndim == 1 and t_app.shape[0] == U_app.shape[0], (t_app.shape, U_app.shape)
    assert U_val.ndim == 2 and U_val.shape[1] == D_in and t_val.shape == (U_val.shape[0],)
    Xa = torch.as_tensor(U_app, dtype=DTYPE); ta = torch.as_tensor(t_app, dtype=DTYPE)
    Xv = torch.as_tensor(U_val, dtype=DTYPE); tv = torch.as_tensor(t_val, dtype=DTYPE)
    chargeur = paquets(U_app, t_app, taille, graine)
    optimiseur = torch.optim.Adam(membre.parameters(), lr=lr)

    hist = dict(app=[], val=[])
    meilleure, etat_meilleur, epoque_meilleure, attente, n_pas = math.inf, None, -1, 0, 0
    diverge = False
    for epoque in range(n_epoques):
        membre.train()
        for X, t in chargeur:
            assert X.ndim == 2 and X.shape[1] == D_in and t.shape == (X.shape[0],), (X.shape, t.shape)
            if not oublier_zero_grad:
                optimiseur.zero_grad()            # 1. remettre les pentes a zero
            S = membre(X)                         # 2. aller : (N_b, 2)
            assert S.shape == (X.shape[0], 2), S.shape
            J = nll_gaussienne(S[:, 0], S[:, 1], t).mean()   # 3. perte : un scalaire
            J.backward()                          # 4. retour : les pentes s'AJOUTENT dans .grad
            optimiseur.step()                     # 5. pas d'Adam
            n_pas += 1
        membre.eval()
        ja, jv = perte_moyenne(membre, Xa, ta), perte_moyenne(membre, Xv, tv)
        hist["app"].append(ja); hist["val"].append(jv)
        if not (math.isfinite(ja) and math.isfinite(jv)):
            diverge = True
            break
        if jv < meilleure:
            meilleure, epoque_meilleure, attente = jv, epoque, 0
            etat_meilleur = copy.deepcopy(membre.state_dict())
        else:
            attente += 1
            if attente >= patience:
                break
    if etat_meilleur is not None:
        membre.load_state_dict(etat_meilleur)
    return dict(hist=hist, epoque_meilleure=epoque_meilleure, val_meilleure=meilleure,
                n_epoques=len(hist["app"]), n_pas=n_pas, diverge=diverge)


def predire_hz(membre: nn.Sequential, U: np.ndarray, y_bar: float, sigma_y: float):
    """Prediction en Hz : mu_Hz = y_bar + sigma_y mu ; sigma_Hz = sigma_y exp(s / 2)."""
    mu, log_var = predire(membre, U)
    return y_bar + sigma_y * mu, sigma_y * np.exp(0.5 * log_var)


# =====================================================================================
# Lot L15 : ensemble de NM = 5 membres et decomposition de la variance.
# Notations (registre notations.md) : NM nombre de membres (la spec ecrit M) ; pour un point,
# chaque membre rend mu_m et sigma_m^2 ; le melange a poids egaux 1/NM a pour moyenne
#   mu_bar = (1/NM) sum_m mu_m
# et pour variance (spec section 4, Lakshminarayanan et al. 2017 section 2.4)
#   sigma_bar^2 = (1/NM) sum_m sigma_m^2  +  (1/NM) sum_m (mu_m - mu_bar)^2
#                 \___ part aleatoire ___/    \______ part epistemique ______/
# La demonstration (objet n. 3 du mode projet) n'est pas ici : elle est a toi.
# Shapes : MU, LOGVAR (NM, n) -- une ligne par membre, une colonne par point.
# =====================================================================================


def entrainer_ensemble(U: np.ndarray, y: np.ndarray, *, NM_: int = NM, part_val: float = 0.2,
                       graine_val: int = 0, **reglages):
    """Entraine NM membres sur le MEME jeu (U, y en Hz) ; seule la graine change : g = 0..NM-1.

    La graine du membre fixe ses poids initiaux (creer_membre) ET l'ordre des paquets (paquets()).
    La separation apprentissage / validation est la meme pour tous les membres (graine_val) :
    la diversite ne vient que de l'initialisation et de l'ordre, comme chez Lakshminarayanan et al.
    y_bar et sigma_y sont estimes sur la partie apprentissage seulement (centrer_reduire).
    Renvoie (membres, infos, y_bar, sigma_y). `reglages` passe a entrainer() (lr, taille, n_epoques, patience).
    """
    assert U.ndim == 2 and y.shape == (U.shape[0],), (U.shape, y.shape)
    Ua, ya, Uv, yv = separer_validation(U, y, part=part_val, graine=graine_val)
    ta, y_bar, sigma_y = centrer_reduire(ya)
    tv = (yv - y_bar) / sigma_y
    membres, infos = [], []
    for g in range(NM_):
        m = creer_membre(g)
        r = entrainer(m, Ua, ta, Uv, tv, graine=g, **reglages)
        assert not r["diverge"], f"le membre {g} a diverge"
        membres.append(m)
        infos.append(dict(graine=g, epoque_meilleure=r["epoque_meilleure"], n_epoques=r["n_epoques"],
                          val_meilleure=r["val_meilleure"]))
    return membres, infos, y_bar, sigma_y


def predire_ensemble(membres, U: np.ndarray):
    """Empile les predictions des membres : MU (NM, n), LOGVAR (NM, n), en unites centrees-reduites."""
    sorties = [predire(m, U) for m in membres]
    MU = np.stack([s[0] for s in sorties])
    LOGVAR = np.stack([s[1] for s in sorties])
    assert MU.shape == LOGVAR.shape == (len(membres), np.asarray(U).shape[0]), MU.shape
    return MU, LOGVAR


def decomposer_variance(MU: np.ndarray, VAR: np.ndarray):
    """Moyenne et variance du melange a poids egaux, variance separee en deux parts.

    MU, VAR : (NM, n), VAR = sigma_m^2 (PAS log sigma^2). On moyenne sur l'axe 0, celui des membres.
    Division par NM (et non NM - 1) : c'est la variance exacte du melange, pas un estimateur.
    Renvoie mu_bar, var_alea, var_epi, var_tot, chacun (n,).
    """
    MU, VAR = np.asarray(MU, float), np.asarray(VAR, float)
    assert MU.ndim == 2 and MU.shape == VAR.shape, (MU.shape, VAR.shape)
    assert np.all(VAR > 0), "VAR doit contenir des variances strictement positives"
    mu_bar = MU.mean(axis=0)                          # (n,)
    var_alea = VAR.mean(axis=0)                       # moyenne des variances
    var_epi = ((MU - mu_bar) ** 2).mean(axis=0)       # dispersion des moyennes, ddof = 0
    return mu_bar, var_alea, var_epi, var_alea + var_epi


def predire_ensemble_hz(membres, U: np.ndarray, y_bar: float, sigma_y: float) -> dict:
    """Prediction de l'ensemble en Hz : moyenne en Hz, les trois variances en Hz^2.

    Retour a l'echelle : mu_Hz = y_bar + sigma_y mu ; une variance se multiplie par sigma_y^2
    (le decalage y_bar ne change aucun ecart, l'etirement sigma_y multiplie chaque ecart au carre par sigma_y^2).
    """
    MU, LOGVAR = predire_ensemble(membres, U)
    mu_bar, va, ve, vt = decomposer_variance(MU, np.exp(LOGVAR))
    s2 = sigma_y ** 2
    return dict(mu=y_bar + sigma_y * mu_bar, var_alea=s2 * va, var_epi=s2 * ve, var_tot=s2 * vt,
                MU=y_bar + sigma_y * MU, VAR=s2 * np.exp(LOGVAR))
