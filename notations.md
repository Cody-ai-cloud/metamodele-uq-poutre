# Notations du projet — registre

*Créé le 6 décembre 2026 à partir des tables de symboles des cours L4, L5, L6, L8, L9, L10 et L11. Complété le 6 décembre avec le lot L12 (et deux lettres du lot L7, qui n'avait pas été relevé), puis avec tes décisions du 6 décembre au soir. Le journal des décisions est en section 4.*

## Règle

1. **Une lettre = un seul objet**, sur tout le projet, pas seulement à l'intérieur d'un cours.
2. Avant d'écrire un cours, Claude relit ce fichier. Une lettre de la section 1 garde le sens qui y est écrit.
3. Une lettre nouvelle est **ajoutée ici avant d'être utilisée**, avec son objet, sa dimension et le lot qui l'introduit.
4. Une lettre de la section 2 (déjà prise deux fois) **n'est jamais réutilisée** pour un objet nouveau.
5. Les lettres d'une source (R&W, HOML, CS229, carnet) qui diffèrent des nôtres sont signalées dans le cours, avec la correspondance.

## 1. Lettres réservées (sens valable de L11 à L17)

### Le système physique

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $L$ | longueur de la poutre | scalaire, m | L4 |
| $b$, $t$ | largeur et épaisseur de section ($b$ est devenu le biais en L12 : voir section 2) | scalaires, m | L4 |
| $E$ | module d'Young | scalaire, Pa | L4 |
| $\rho$ | masse volumique | scalaire, kg/m³ | L4 |
| $k_{\theta}$ | raideur de rotation de la liaison vissée | scalaire, N·m/rad | L4 |
| $m_{p}$ | masse ponctuelle en bout | scalaire, kg | L4 |
| $f_{1}$ | première fréquence propre, la sortie à prédire | scalaire, Hz | L4 |
| $\kappa$ | raideur de liaison adimensionnelle, $k_{\theta}L/(EI)$ | scalaire | L4 |
| $\gamma$ | rapport de masse de bout, $m_{p}/(\rho A L)$ | scalaire | L4 |

### Les données

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $\mathbf{u}$, $\mathbf{u}^{(i)}$, $u_{j}$ | point d'entrée normalisé ; $i$-ème exemple ; composante $j$ | $\mathbb{R}^{4}$ | L6 |
| $D$ | dimension de l'entrée, $D=4$ | entier | L6 |
| $N$, $N_{\star}$ | nombre de points d'apprentissage, de test | entiers | L6, L8 |
| $X$, $X_{\star}$ | points d'apprentissage, de test, un par ligne | $\mathbb{R}^{N\times D}$, $\mathbb{R}^{N_{\star}\times D}$ | L8 |
| $\mathbf{y}$, $y^{(i)}$ | $f_{1}$ centré-réduit | $\mathbb{R}^{N}$ | L8 |
| $\sigma_{y}$ | écart-type de $f_{1}$ sur le jeu (ddof = 0) | scalaire, Hz | L8 |
| $d(\mathbf{u})$ | distance au domaine d'apprentissage | scalaire $\geq 0$ | L6 |
| $i$ ; $j$ | indice d'exemple ; indice de composante | entiers | L6 |

### Le processus gaussien

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $\sigma_{f}$, $\sigma_{n}$ | écart-type a priori ; écart-type du bruit | scalaires $\gt 0$ | L8 |
| $\ell_{j}$, $\boldsymbol{\ell}$ | longueur de corrélation de la composante $j$ | $\mathbb{R}^{4}$ | L8 |
| $r$ | distance réduite par les $\ell_{j}$ | scalaire $\geq 0$ | L8 |
| $K$, $K_{\sigma}$, $K_{\star}$ | covariance sans bruit ; avec bruit et jitter ; test–apprentissage | $\mathbb{R}^{N\times N}$, $\mathbb{R}^{N\times N}$, $\mathbb{R}^{N\times N_{\star}}$ | L8 |
| $\varepsilon$ | jitter, $10^{-6}\operatorname{tr}(K)/N$ | scalaire | L8 |
| $C$ | facteur de Cholesky, $K_{\sigma}=CC^{\top}$ | $\mathbb{R}^{N\times N}$ | L10 |
| $\boldsymbol{\alpha}$ | $K_{\sigma}^{-1}\mathbf{y}$ | $\mathbb{R}^{N}$ | L8 |
| $\mu_{\star}$, $\sigma_{\star}^{2}$ | moyenne et variance prédites | scalaires | L8 |
| $\mathcal{L}$ ; $T_{1}, T_{2}, T_{3}$ | log-vraisemblance marginale ; ses trois termes | scalaires | L9 |
| $\boldsymbol{\psi}$, $\psi_{a}$ | les six hyperparamètres $(\sigma_{f},\ell_{1..4},\sigma_{n})$ | $\mathbb{R}^{6}$ | L8 |
| $\boldsymbol{\eta}$, $\eta_{a}$ | $\log\boldsymbol{\psi}$ | $\mathbb{R}^{6}$ | L10 |
| $a$ | indice d'hyperparamètre, de 1 à 6 | entier | L10 |
| $\dot{K}_{a}$ ; $\Xi$ | $\partial K_{\sigma}/\partial\eta_{a}$ ; $\boldsymbol{\alpha}\boldsymbol{\alpha}^{\top}-K_{\sigma}^{-1}$ | $\mathbb{R}^{N\times N}$ | L10 |
| $\mathbf{g}$, $g_{a}$ | **gradient** $\nabla_{\boldsymbol{\eta}}\mathcal{L}$ ; sa composante $a$ | $\mathbb{R}^{6}$ | L10 |

### L'optimisation (L11)

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $\tau$ | numéro d'itération d'une montée | entier | L11 |
| $\boldsymbol{\eta}^{[\tau]}$, $\mathbf{g}^{[\tau]}$ | point et gradient au pas $\tau$ | $\mathbb{R}^{6}$ | L11 |
| $\boldsymbol{\delta}^{[\tau]}$ | pas effectué, $\boldsymbol{\eta}^{[\tau+1]}-\boldsymbol{\eta}^{[\tau]}$ | $\mathbb{R}^{6}$ | L11 |
| $\mathcal{H}$ | moins la matrice des dérivées secondes de $\mathcal{L}$ | $\mathbb{R}^{6\times 6}$ | L11 |
| $B^{[\tau]}$ | courbure devinée, estimation de $\mathcal{H}$ | $\mathbb{R}^{6\times 6}$ | L11 |
| $\lambda$, $\lambda_{i}$ | **valeur propre**, toujours en précisant de quelle matrice | scalaire | L5, L11 |
| $\boldsymbol{\eta}^{*}$, $\mathcal{L}^{*}$ | meilleur point trouvé, sa note | $\mathbb{R}^{6}$ ; scalaire | L11 |

### M0 (L7) — lettres relevées le 6 décembre

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $p$ | nombre de paramètres réglables d'un modèle (M0 : 35 ; un membre de M2 : 4 610) | entier | L7, L12 |
| $z$ | quantile de la loi normale, $1{,}96$ pour 95 % | scalaire | L7 (repris en L16) |

### Le réseau de M2 (L12) — décisions des 6 et 8 décembre

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $q$ | nombre de neurones d'une couche cachée (= dimension des features apprises, sens de la spec §8) | entier, 64 | L12 |
| $W^{[1]}, W^{[2]}, W^{[3]}$ | poids des couches, une ligne par neurone (forme : sorties × entrées), comme CS229 et PyTorch | $q\times D$, $q\times q$, $2\times q$ | L12 |
| $b^{[1]}, b^{[2]}, b^{[3]}$ ; $b^{[1]}_{3}$ | biais des couches (vecteurs, sans gras, comme CS229) ; biais du neurone 3 | $\mathbb{R}^{q}$, $\mathbb{R}^{q}$, $\mathbb{R}^{2}$ ; scalaire | L12 |
| $Z^{[k]}$ ; $Z^{[1]}_{3}$ | pré-activation de la couche $k$ : vecteur pour un point ($W\mathbf{u} + b$), matrice pour un paquet ($XW^{\top} + \mathbf{1}_{N}b^{\top}$, un point par ligne) ; celle du neurone 3 | $\mathbb{R}^{q}$ ou $N\times q$ ; scalaire | L12 |
| $\mathrm{Weights}$ | tous les poids et biais d'un réseau, mis bout à bout, écrit en entier comme une variable de programme (la spec écrit $\boldsymbol{\phi}$) | $\mathbb{R}^{p}$ | L12 |
| $\mu_{\mathrm{Weights}}$, $\log\sigma^{2}_{\mathrm{Weights}}$, $\sigma^{2}_{\mathrm{Weights}}$ | moyenne, log-variance, variance prédites par un réseau | scalaires | L12 |
| $W_{\text{éq}}$, $b_{\text{éq}}$ | étape affine équivalente à un réseau sans activation | $2\times D$, $\mathbb{R}^{2}$ | L12 |
| $N_{\mathrm{batch}}$ | taille d'un paquet (*mini-batch*) | entier | L12 |
| $N_{\mathrm{M}}$ | nombre de membres de l'ensemble M2 (« NM » ; la spec écrit $M$) | entier, 5 | L12, sert en L15 |
| $\mathbf{1}_{N}$ | vecteur de $N$ uns | $\mathbb{R}^{N}$ | L12 |

La sortie de l'activation s'écrit $\mathbf{u}^{[k]}=\tanh(Z^{[k]})$ depuis L13 ($a$, la lettre de CS229 §7.3, est l'indice d'hyperparamètre). Dans le code : `W`, `b`, `Z`, `NM`, comme dans les formules.

### La rétropropagation (L13) — décisions du 10 décembre

| Symbole | Objet | Dimension | Depuis |
|---|---|---|---|
| $J$ | perte : un seul nombre qui mesure l'écart sur tout le paquet (lettre de CS229) | scalaire | L13 |
| $\mathrm{Cible}$, $\mathrm{Cible}^{(i)}$ | cibles d'une perte de test, écrites en entier comme $\mathrm{Weights}$ ; celles du point $i$ | $N\times 2$ ; $\mathbb{R}^{2}$ | L13 |
| $g_{j}$ | composante $j$ du gradient $\mathbf{g}=\nabla_{\mathrm{Weights}}J$ ($j$ garde son sens « indice de composante ») | scalaire | L13 |
| $\operatorname{erreur}$ | erreur relative d'un contrôle par différences finies, $\lVert\mathbf{g}^{\mathrm{an}}-\mathbf{g}^{\mathrm{DF}}\rVert/\max(\lVert\mathbf{g}^{\mathrm{an}}\rVert,\lVert\mathbf{g}^{\mathrm{DF}}\rVert)$ (écriture du lot L10) | scalaire | L10, L13 |
| $\mathbf{u}^{[k]}$ | entrée du niveau $k+1$, ce qui entre dans la couche $k+1$ : $\mathbf{u}^{[0]}=\mathbf{u}$ (pour un paquet, $X$) ; $\mathbf{u}^{[k]}=\tanh(Z^{[k]})$ pour une couche cachée. Lettre de CS229 §7.4.2 ; vecteur pour un point, matrice pour un paquet, comme $Z$ ($U$ majuscule reste interdit) | $\mathbb{R}^{q}$ ou $N\times q$ | L13 |

Dans le code : `J`, `Cible`, `j`, `u_in`, `u_sortie`, `du`, comme dans les formules. Essai du cours L13 : une flèche au-dessus d'un vecteur, deux flèches au-dessus d'une matrice. Les deux flèches sont abandonnées à partir de L14 (11 déc.).

### Conventions d'écriture

- Exemple en exposant entre parenthèses $x^{(i)}$ ; composante en indice $x_{j}$ ; itération en exposant entre crochets $x^{[\tau]}$ (L11 ; voir la ligne suivante).
- Numéro de couche d'un réseau en exposant entre crochets $W^{[1]}$, comme CS229 (décision du 8 déc.). L'itération $x^{[\tau]}$ de L11 changera d'écriture quand elle reviendra (L14).
- Un *batch* s'appelle un **paquet** : « lot » désigne une séance du carnet.
- $\star$ en indice : point de test. Ce n'est pas une lettre-objet.
- Dans les noms de fichiers (`train_N50_g0`), « g0 » est le numéro du tirage : ce n'est pas un symbole mathématique.

## 2. Collisions déjà commises — lettres à ne pas réutiliser pour un objet nouveau

| Lettre | Sens et lot où elle apparaît | Sens retenu (section 1) |
|---|---|---|
| $g$ | plus grand intervalle vide (L6) ; radicande de Cholesky $g_{i}$ (L9) ; gradient (L10, L11) | gradient |
| $\eta$ | valeurs propres de $K$, $\eta_{k}$ (L8) ; précision machine (L9) ; $\log\boldsymbol{\psi}$ (L10, L11) | $\log\boldsymbol{\psi}$ |
| $\tau$ | temps (L4, L5) ; taux d'inadmissibilité $\tau_{k}$ (L6) ; valeurs propres de $K_{\sigma}$ (L9) ; numéro d'itération (L11) | numéro d'itération |
| $\kappa$ | raideur adimensionnelle (L4) ; valeurs propres de $K$, $\kappa_{k}$ (L9) ; profil de Matérn $\kappa=PQ$ (L10) | raideur adimensionnelle |
| $\gamma$ | rapport de masse (L4) ; largeur du noyau chez HOML (L6) ; $\gamma_{n}$ (L8, D3) ; contribution d'un point $\gamma_{i}$ (L9) | rapport de masse |
| valeurs propres | $\lambda$ (L5, L11), $\eta_{k}$ (L8), $\kappa_{k}$ et $\tau_{k}$ (L9) | $\lambda$ |
| $\lambda$ | valeur propre (L5, L11) ; facteur de dilatation (L6) ; pénalité Ridge (L7) | valeur propre |
| $\ell$ | longueur d'un élément de maillage (L4, L5) ; longueur de corrélation (L8 et suite) | longueur de corrélation |
| $L$ | longueur de poutre (L4) ; facteur de Cholesky (L9) | longueur de poutre ; Cholesky $=C$ |
| $K$ | raideur (L4, L5) ; covariance (L8 et suite) | covariance |
| $I$ | moment quadratique (L4–L6) ; identité (L8 et suite) | identité dans la partie apprentissage |
| $M$ | masse (L4, L5) ; métrique R&W (L6, L8) ; nombre de tests du carnet (L8) ; nombre de membres de l'ensemble (spec §4) | masse, partie physique seulement ; le nombre de membres s'écrit $N_{\mathrm{M}}$ (décidé le 6 déc.) |
| $h$ | taille de maille (L4, L5) ; demi-largeur $h_{j}$ (L6) ; pas de différences finies (L10) | pas de différences finies |
| $\delta$ | perturbation (L5) ; Kronecker $\delta_{ij}$ (L4) ; décalage de diagonale (L9) ; $\delta_{\mathrm{mach}}$ (L10) ; pas d'optimisation (L11) | pas d'optimisation |
| précision machine | $\varepsilon$ (L5), $\eta$ (L9), $\delta_{\mathrm{mach}}$ (L10) | **à trancher** |
| $c$ | rotation de corps rigide (L5) ; centre $c_{j}$ (L6) ; vecteur $\mathbf{c}$ (L9) ; constante muette (L10) ; $K_{\sigma}=cI$ (L11, D4) | **à trancher** |
| $\alpha$ | $K_{\sigma}^{-1}\mathbf{y}$ (L8–L10) ; fraction de pas $\alpha_{\mathrm{ls}}$ (L11) | $K_{\sigma}^{-1}\mathbf{y}$ |
| $d$ | distance au domaine (L4, L6) ; direction proposée $\mathbf{d}^{[\tau]}$ (L11) | distance au domaine |
| $B$ | bloc $2\times 2$ de $K$ (L8) ; courbure devinée $B^{[\tau]}$ (L11) | courbure devinée |
| $b$ | largeur de section (L4) ; biais $b^{[k]}$ (L12, décision du 8 déc.) | biais dans les lots M2 ; la largeur prendra une autre lettre si elle revient |
| crochets $[\cdot]$ | itération $x^{[\tau]}$ (L11) ; numéro de couche $W^{[k]}$ (L12, décision du 8 déc.) | numéro de couche ; l'itération changera d'écriture en L14 |
| $\beta$ | nombre d'onde (L4–L6) ; bruit d'arrondi de $\mathcal{L}$ (L11) | nombre d'onde |
| $\rho$ | masse volumique (L4) ; $\rho_{p}$ (L10) ; corrélation de Matérn (explication orale du 6 déc.) | masse volumique |
| $T$ | énergie cinétique (L4) ; strate $T_{k}$ (L6) ; termes $T_{1..3}$ (L9) | termes de $\mathcal{L}$ |
| $V$ | énergie (L4), volume (L6), vecteurs propres (L8, L9) | **à trancher** |
| $U$ | énergie (L5) ; matrice des points (L6) ; triangulaire scipy (L9) | **à trancher** |
| $\Delta$ | écart entre deux points $\Delta_{j}^{(pq)}$ (L10) | écart entre deux points |
| $W$ | déformée modale $W(x)$ (démonstration de L5, relevée le 6 déc.) ; poids d'une couche (L12) | poids (décidé le 6 déc.) ; $W(x)$ reste dans la partie physique |
| $\phi$ | modes propres $\boldsymbol{\phi}_{i}$ (spec §2, L4) ; paramètres d'un réseau $\boldsymbol{\phi}$ (spec §4) | modes propres ; les paramètres du réseau s'écrivent $\mathrm{Weights}$ (décidé le 6 déc.) |

## 3. Choix à valider (une ligne chacun)

- Précision machine : $\varepsilon_{\mathrm{mach}}$ partout, à côté du jitter $\varepsilon$ ?
- Le $c$ de D4 (L11) : lui donner une lettre libre (ni $s$, réservé aux valeurs singulières, ni $v$, déjà pris en L9 et L10).
- $\alpha_{\mathrm{ls}}$ et $\mathbf{d}^{[\tau]}$ (L11) : les renommer pour libérer $\alpha$ et $d$ ?
- Le $\beta$ du plancher de précision (L11) : le renommer ?

- La flèche simple sur les vecteurs (essai du cours L13) : à garder à partir de L14, ou retour au gras $\mathbf{u}$ ?

Tant que ces choix ne sont pas tranchés, ces lettres ne sont pas employées dans un cours nouveau.

## 4. Journal des décisions

| Date | Lot | Décision | Effet |
|---|---|---|---|
| 6 déc. 2026 | L11 | Création du registre à partir des tables de symboles de L4 à L11 ; le registre fait foi (consigne, section 9). | $\mathbf{g}$ = gradient ; lettres prises deux fois listées en section 2. |
| 6 déc. 2026 | L12 | Relevé de deux lettres du lot L7, absent du registre. | $p$ = nombre de paramètres d'un modèle ; $z$ = quantile $1{,}96$ (L7, L16). |
| 6 déc. 2026 | L12 | Poids : $W$, comme CS229 et PyTorch. | $W(x)$ de L5 reste dans la partie physique. |
| 6 déc. 2026 | L12 | Biais : $B$ majuscule (CS229 : $b$, pris par la largeur). | Troisième sens de $B$ (après L8 et L11), séparé par l'exposant $\langle k\rangle$. Contraire à la règle 4 : appliqué à ta demande, signalé le 6 déc., **à confirmer**. *Remplacé le 8 déc.* |
| 6 déc. 2026 | L12 | Pré-activation : $Z$ majuscule, pour un point comme pour un paquet. | Remplace $\boldsymbol{\zeta}$, proposé puis abandonné ; $z$ minuscule reste le quantile. |
| 6 déc. 2026 | L12 | Numéro de couche entre chevrons, $W^{\langle 1\rangle}$. | Les crochets restent à l'itération $[\tau]$. *Remplacé le 8 déc.* |
| 6 déc. 2026 | L12 | Largeur cachée : $q$ (CS229 : $m$). | Sens de la spec §8 (dimension des features apprises). |
| 6 déc. 2026 | L12 | Paramètres d'un réseau : $\mathrm{Weights}$, écrit en entier. | Remplace le $\boldsymbol{\phi}$ de la spec pour le réseau ; $\boldsymbol{\phi}_{i}$ reste aux modes propres. |
| 6 déc. 2026 | L12 | Nombre de membres : $N_{\mathrm{M}}$ (« NM »). | Remplace le $M$ de la spec ; $M$ reste la masse. |
| 6 déc. 2026 | L12 | Le biais proposé $\boldsymbol{\nu}$ est abandonné. | $\nu$ et $\zeta$ restent libres, aucun sens dans le projet. |
| 8 déc. 2026 | L12 | Biais : $b$ minuscule, sans gras, comme CS229 ; le $B$ majuscule du 6 déc. est abandonné. | $b$ quitte la largeur de section (L4), qui prendra une autre lettre si elle revient ; $B$ reste la courbure devinée de L11. |
| 8 déc. 2026 | L12 | Numéro de couche entre crochets, $W^{[1]}$, comme CS229 ; les chevrons du 6 déc. sont abandonnés. | Les crochets quittent l'itération $[\tau]$ de L11, qui changera d'écriture quand elle reviendra (L14). |
| 10 déc. 2026 | L13 | Cibles : $\mathrm{Cible}$ ; indice d'un paramètre : $j$ ; erreur relative : $\operatorname{erreur}$ ; perte : $J$. | La première version du cours L13 écrivait $T$, $c$ et $\varepsilon_{\mathrm{rel}}$ : contraire aux règles 1 et 4 ($T$ et $c$ en section 2, $\varepsilon$ = jitter). Corrigé dans la page et dans le code (`src/backprop_numpy.py`, `tests/test_backprop.py`, `tools/l13_chiffres.py`, `tools/mutation_l13.py`). |
| 11 déc. 2026 | L13 | Entrée de niveau : $\mathbf{u}^{[k]}$ (comme CS229 §7.4.2), au lieu du $X^{[k]}$ proposé ; numéro de couche entre crochets, confirmé. | « L'activation n'a pas de lettre » est remplacé ; $\mathbf{u}^{[0]}=\mathbf{u}$. Page L13 et code (`u_in`, `u_sortie`, `du`) mis à jour. |
| 11 déc. 2026 | L13 | Les deux flèches au-dessus d'une matrice sont abandonnées pour les séances suivantes. | Matrices écrites sans marque, comme avant L13 ($W^{[k]}$, $Z^{[k]}$, $X$) ; la page et le notebook L13 restent tels quels. |
