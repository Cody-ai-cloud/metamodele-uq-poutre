<h1 align="center"><ins>Métamodèle à incertitude calibrée pour une étude paramétrique de dynamique des structures</ins></h1>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/tests-pytest-brightgreen" alt="Tests pytest">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
</p>

> **Un métamodèle peut-il remplacer une étude paramétrique en éléments finis, et savoir quand il n'a pas le droit de répondre ?**

![Figure 1 — Couverture à 95 % par coquille de distance, trois modèles](rapport/figures/figure1_couverture.png)

**Figure 1 —** Taux de couverture empirique de l'intervalle à 95 %, par coquille de distance au domaine d'apprentissage ($`S_{0}`$ interpolation → $`S_{3}`$ extrapolation lointaine), avec $`N = 400`$ points d'apprentissage. Barres : minimum–maximum sur 3 graines d'apprentissage. Bande grise : incertitude d'échantillonnage sur 200 points de test (± 0,030).

---

## Résumé

- **Question.** Un substitut rapide d'un calcul éléments finis est-il capable de signaler lui-même qu'il extrapole ?
- **Donnée.** Un simulateur de poutre écrit et vérifié par l'auteur (poutre d'Euler-Bernoulli à liaison élastique en rotation), 3 050 évaluations, aucune donnée industrielle.
- **Modèles.** M0 régression Ridge polynomiale (témoin), M1 processus gaussien écrit à la main (gradient de la vraisemblance marginale dérivé et testé), M2 deep ensemble de cinq réseaux.
- **Résultat.** Avec $`N = 400`$ points d'apprentissage, le processus gaussien garde une couverture entre 0,968 et 0,995 sur les quatre coquilles de test ; le deep ensemble passe de 0,978 dans le domaine à 0,363 en extrapolation lointaine, la régression Ridge de 0,965 à 0,207.
- **Limite.** M1 est conservateur plutôt que calibré (ses intervalles sont plus larges que nécessaire : ils contiennent la vraie valeur plus souvent que les 95 % annoncés) ; l'étude porte sur une seule poutre, une seule sortie et un seul réglage de M2.

📄 **Rapport de synthèse** : [`Rapport_Metamodele_Synthese.pdf`](Rapport_Metamodele_Synthese.pdf), directement à la racine du dépôt.
📚 **Version longue** : [`rapport/Rapport_metamodele_Version01.pdf`](rapport/Rapport_metamodele_Version01.pdf).

---

## Objectif

### Ce que l'on teste

Le projet ne cherche pas le modèle le plus précis. Il cherche à savoir si l'incertitude annoncée par un modèle reste **honnête** quand on l'interroge de plus en plus loin de ses données d'apprentissage. Quatre hypothèses sont mises à l'épreuve :

1. Le témoin M0, à incertitude constante, échoue dès qu'on sort du domaine d'apprentissage.
2. Un processus gaussien à noyau fixé (M1) garde une couverture proche de 95 % même en extrapolation, parce que sa variance prédictive grandit avec la distance aux données.
3. Un deep ensemble (M2), même bien couvert dans le domaine, devient surconfiant quand on s'en éloigne.
4. Les longueurs de corrélation apprises par M1 retrouvent d'elles-mêmes la structure physique du problème, résumée par le groupement adimensionnel $`\kappa = k_{\theta}L/(EI)`$.

### Comment on s'y prend par le code

L'expérience est une chaîne de cinq briques, chacune dans son propre module :

```mermaid
flowchart LR
    A["Simulateur EF<br/>beam_fem.py"] --> B["Plan d'expérience<br/>doe.py"]
    B --> C["Entraînement<br/>M0 · M1 · M2"]
    C --> D["Évaluation<br/>calibration.py"]
    D --> E["Figures<br/>figures.py"]
```

1. **Simuler.** Un code éléments finis calcule la première fréquence propre $`f_{1}`$ de la poutre ; il est d'abord vérifié par des tests automatisés.
2. **Échantillonner.** On génère 12 jeux d'apprentissage dans le domaine nominal, et 4 coquilles de test placées à une distance contrôlée de ce domaine.
3. **Entraîner.** Les trois modèles apprennent sur exactement les mêmes points.
4. **Évaluer.** Sur chaque coquille, on mesure si les intervalles à 95 % contiennent bien la vraie valeur (couverture), leur largeur et la NLL.
5. **Comparer.** Les trois figures du rapport sont produites à partir de ces métriques.

---

## Présentation de la construction du projet

### 1. Le système physique

Une poutre console en alliage d'aluminium, discrétisée en $`n_{e} = 20`$ éléments de poutre (2 nœuds, 2 degrés de liberté par nœud). L'encastrement n'est pas parfait : on bloque le déplacement $`w_{1} = 0`$ et on ajoute une raideur de rotation $`k_{\theta}`$ au terme diagonal $`(\theta_{1}, \theta_{1})`$ de la matrice de raideur. Ce seul scalaire modélise un assemblage vissé et balaie toute la transition, de l'appui simple ($`f_{1} \to 0`$) à l'encastrement parfait.

La grandeur prédite est la première fréquence propre $`f_{1}`$ (Hz), solution de

$$K\,\boldsymbol{\phi}_{i} = \omega_{i}^{2}\,M\,\boldsymbol{\phi}_{i}, \qquad f_{i} = \frac{\omega_{i}}{2\pi}$$

en fonction de quatre paramètres : $`\log_{10}k_{\theta}`$, l'épaisseur $`t`$, le module d'Young $`E`$ et une masse de bout $`m_{p}`$. La réponse en $`\log_{10}k_{\theta}`$ est une sigmoïde fortement non linéaire.

### 2. Un plan d'expérience où la distance est contrôlée

Les paramètres sont normalisés en $`\mathbf{u} \in \mathbb{R}^{4}`$, de sorte que le domaine d'apprentissage soit $`\mathcal{D}_{0} = \{\mathbf{u} : \lVert\mathbf{u}\rVert_{\infty} \leq 1\}`$. La distance au domaine d'apprentissage

$$d(\mathbf{u}) = \lVert\mathbf{u}\rVert_{\infty}$$

est une **variable contrôlée par construction**, pas une quantité calculée après coup.

| Jeu | Contenu |
|---|---|
| Apprentissage | Hypercube latin sur $`\mathcal{D}_{0}`$, $`N \in \{50, 100, 200, 400\}`$, 3 graines par taille (12 jeux) |
| Test $`S_{0}`$ | $`d \in [0 ; 1{,}0]`$ — interpolation, 200 points |
| Test $`S_{1}`$ | $`d \in \,]1{,}0 ; 1{,}25]`$ — extrapolation proche, 200 points |
| Test $`S_{2}`$ | $`d \in \,]1{,}25 ; 1{,}5]`$ — extrapolation moyenne, 200 points |
| Test $`S_{3}`$ | $`d \in \,]1{,}5 ; 2{,}0]`$ — extrapolation lointaine, 200 points |

Les points physiquement inadmissibles ($`m_{p} < 0`$) sont **rejetés**, pas projetés. Part inadmissible par coquille : 0 %, 16,9 %, 22,8 % et 28,8 % de $`S_{0}`$ à $`S_{3}`$.

### 3. Trois modèles, trois façons de dire « je ne sais pas »

<!-- À VÉRIFIER : ajuster les codes couleur (lightgrey, 1f77b4, a3195b) sur ceux de figures.py -->
| Modèle | Principe | Incertitude |
|---|---|---|
| ![M0](https://img.shields.io/badge/M0-lightgrey) | Ridge polynomiale, degré 3 | Constante partout |
| ![M1](https://img.shields.io/badge/M1-1f77b4) | Processus gaussien, Matérn 5/2 | Grandit loin des données |
| ![M2](https://img.shields.io/badge/M2-a3195b) | Deep ensemble, 5 réseaux | Désaccord entre réseaux |

- **M0** — 35 coefficients, $`\lambda`$ choisi par validation croisée à 5 plis ; son incertitude est un écart-type hors-pli, donc de même largeur partout.
- **M1** — longueurs de corrélation par dimension (ARD), écrit à la main : Cholesky, vraisemblance marginale, gradient analytique, optimisation L-BFGS-B à 5 départs ; loin des données, sa variance remonte vers $`\sigma_{f}^{2}`$.
- **M2** — 5 perceptrons $`4 \to 64 \to 64 \to 2`$ (tanh) à sortie gaussienne, entraînés par log-vraisemblance négative ; sa variance est la moyenne des variances prédites plus la dispersion des moyennes entre membres.

### 4. Mesurer une honnêteté

| Métrique | Ce qu'elle dit |
|---|---|
| Couverture empirique à 95 % | l'incertitude est-elle **honnête** ? |
| Largeur médiane de l'intervalle | reste-t-elle **utile** ? |
| NLL moyenne | est-elle **informative** ? |
| Diagramme de fiabilité | couverture nominale contre observée, sur tous les niveaux |
| RMSE | situe la précision, sans intérêt propre |

---

## Résultats principaux ($`N = 400`$)

| | ![M0](https://img.shields.io/badge/M0-lightgrey) | ![M1](https://img.shields.io/badge/M1-1f77b4) | ![M2](https://img.shields.io/badge/M2-a3195b) |
|---|---|---|---|
| Couverture $`S_{0}`$ | 0,965 | 0,992 | 0,978 |
| Couverture $`S_{3}`$ | 0,207 | 0,968 | 0,363 |
| RMSE $`S_{3}`$ (Hz) | — | 0,96 | 0,91 |
| Largeur $`S_{3}`$ (Hz) | 3,03 | 9,54 | 0,49 |

*Couverture de l'intervalle à 95 % ; largeur médiane de l'intervalle.*

**En extrapolation lointaine, M1 et M2 se trompent autant, mais l'intervalle de M2 est 20 fois plus étroit : même précision, honnêteté opposée.**

![Figure 2 — Couverture en fonction de N, coquille S2](rapport/figures/figure2_taille.png)

**Figure 2 — effet de taille.** En $`S_{2}`$, plus on donne de données à M2, moins il est honnête : couverture de 0,707 à $`N = 50`$ à 0,538 à $`N = 400`$, pendant que sa RMSE baisse de 1,61 à 0,56 Hz.

![Figure 3 — Longueurs ARD apprises et réponse en fonction de kappa](rapport/figures/figure3_structure.png)

**Figure 3 — structure retrouvée.** Les longueurs ARD apprises classent $`k_{\theta}`$, $`t`$ et $`E`$ dans l'ordre que prévoit le groupement $`\kappa`$, sans qu'on le lui dise.

- **Mécanisme.** M1 mesure « loin des données » avec une distance posée a priori, réglée par ses longueurs $`\ell_{j}`$ ; un réseau entraîné la mesure avec une géométrie implicite, apprise, et rien n'oblige ses membres à se contredire là où ils n'ont rien vu.

<br>

***

## Mode d'emploi

***

### Les trois programmes

À lancer dans cet ordre, depuis la racine du dépôt :

<!-- À VÉRIFIER : noms réels des programmes et durées mesurées -->
| Ordre | Programme | À quoi il sert | Résultat |
|---|---|---|---|
| 1 | `doe.py` | Génère les jeux d'apprentissage et de test | `data/` |
| 2 | `calibration.py` | Entraîne M0, M1, M2 et calcule les métriques | `data/` |
| 3 | `figures.py` | Trace les trois figures | `rapport/figures/` |

Les programmes sont dans `src/`. Le premier appelle le simulateur sur chaque point (quelques secondes) ; le deuxième entraîne les trois modèles sur les 12 jeux et les évalue sur les 4 coquilles (~ X min) ; le troisième relit les métriques de `data/tableau_metriques.json`.

Les résultats sont reproductibles au bit près (graines entières fixées, calculs en float64, un seul fil de calcul pour PyTorch) : on retrouve exactement les chiffres du tableau « Résultats principaux ».

Le notebook `notebooks/resultats.ipynb` reprend ensuite les figures et permet d'inspecter les prédictions point par point.

---

## Vérification du simulateur

Avant d'entraîner le moindre modèle, le simulateur est vérifié par des **tests automatisés** (`tests/test_fem.py`, lancés par `pytest`). Ils suivent la logique du code, de la référence jusqu'à la réponse complète :

1. **Un oracle indépendant.** Les constantes $`\beta_{1}L`$ codées en dur dans le simulateur sont recalculées par recherche de racine dans un module séparé, sans aucune ligne de code commune : une référence qui partage du code avec le calcul testé ne teste rien.
2. **Les propriétés de section.** Aire $`A = bt`$ et moment quadratique $`I = bt^{3}/12`$, contrôlés directement.
3. **La symétrie des matrices.** $`K`$ et $`M`$ sont exactement symétriques, avant et après conditions aux limites : le solveur ne lit qu'un triangle, une faute de signe dans l'autre serait invisible.
4. **Les dimensions.** $`2(n_{e}+1)`$ degrés de liberté à l'assemblage, puis $`2n_{e}+1`$ après conditions aux limites : la rotation à l'encastrement reste bien libre.
5. **Le placement des termes physiques.** $`k_{\theta}`$ modifie un seul terme, celui de la rotation à l'encastrement ; $`m_{p}`$ modifie un seul terme, le déplacement du dernier nœud, jamais sa rotation.
6. **La convergence en maillage.** L'écart à la solution exacte décroît avec le raffinement et se stabilise entre 20 et 50 éléments, ce qui justifie le choix $`n_{e} = 20`$.
7. **La solution analytique de la poutre console.** Écart inférieur à 0,1 % à 20 éléments contre la racine recalculée de $`\cos x \cosh x + 1 = 0`$ (et non contre l'arrondi 1,8751).
8. **Des lois d'échelle exactes.** $`f_{1} \propto t`$ et $`f_{1} \propto \sqrt{E}`$ : deux oracles qui ne dépendent pas du tout des éléments finis.
9. **Le cas limite bas.** Quand $`k_{\theta} \to 0`$, apparition du mode de corps rigide ($`f_{1}/f_{2} < 10^{-4}`$, critère sans dimension) et premier mode élastique de l'appui simple ($`\beta_{1}L = 3{,}9266`$).
10. **Le comportement d'ensemble.** $`f_{1}`$ croît avec $`k_{\theta}`$ sur dix décades, ses deux asymptotes rejoignent le corps rigide et la console, et une masse de bout fait baisser la fréquence.
11. **La porte d'entrée du plan d'expérience.** Le calcul par lots donne exactement les mêmes valeurs que le calcul point par point, et refuse une entrée de mauvaise forme.
12. **La validité du groupement $`\kappa`$.** À $`m_{p} = 0`$, $`\kappa`$ résume exactement la réponse ; dès que $`m_{p} \neq 0`$, il ne suffit plus (34 % d'écart entre deux épaisseurs à $`\kappa`$ égal). C'est le garde-fou de la figure 3.

La qualité des tests est elle-même contrôlée par **mutation** : des erreurs volontairement introduites dans le code doivent faire échouer les tests. Les autres briques ont leurs propres tests dans `tests/` (Cholesky, noyaux, gradient du GP contre différences finies, Ridge, réseau, ensemble, calibration), et le processus gaussien est validé contre scikit-learn (écart de $`2{,}7\times10^{-12}`$ sur la log-vraisemblance à hyperparamètres fixés).

---

## Limites

- **M1 est conservateur plutôt que calibré.** Sa couverture monte jusqu'à 0,995 en $`S_{2}`$ : ses intervalles sont plus larges que nécessaire. C'est le bon côté de l'erreur pour un usage de justification en bureau d'études, mais un intervalle trop large perd en utilité, et c'est pourquoi la largeur médiane est toujours publiée à côté de la couverture.
- **Le groupement $`\kappa`$ n'explique qu'une partie de la réponse.** Il fixe la forme de la transition entre appui simple et encastrement, mais pas l'échelle de fréquence, que l'épaisseur et la masse de bout pilotent aussi. Les longueurs apprises par M1 mélangent donc les deux effets, et ne se lisent pas comme une simple mesure de l'importance de chaque paramètre.
- **Le périmètre de l'expérience est étroit.** Une seule poutre, une seule sortie ($`f_{1}`$), un seul réglage de M2 et trois graines d'apprentissage. Les conclusions sont établies sur ce système ; leur généralisation à d'autres structures, à d'autres architectures de réseau ou à des sorties multiples reste une hypothèse.
- **Les coquilles extérieures sont asymétriques.** Les points de masse négative étant rejetés, les coquilles $`S_{1}`$ à $`S_{3}`$ ne contiennent que le côté $`m_{p} \geq 0`$ (jusqu'à 28,8 % de points écartés en $`S_{3}`$). L'extrapolation n'est donc testée que dans une partie des directions possibles.

## Ouvertures

- **Deep kernel learning** : rendre explicite la géométrie apprise par le réseau, en plaçant un noyau sur ses représentations internes.
- **Apprentissage actif** : choisir le prochain calcul éléments finis là où la variance prédictive est maximale.
- **Extension multimodale** : accélérométrie mesurée, champs de déplacement, comptes rendus d'essai.

---

## Références

- C. E. Rasmussen, C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006 (chap. 2 et 5, éq. 5.9).
- B. Lakshminarayanan, A. Pritzel, C. Blundell, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, *On Calibration of Modern Neural Networks*, ICML 2017.
- V. Kuleshov, N. Fenner, S. Ermon, *Accurate Uncertainties for Deep Learning Using Calibrated Regression*, ICML 2018.
- A. Jacot, F. Gabriel, C. Hongler, *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*, NeurIPS 2018.
- O. Laurent, A. Lafage, E. Tartaglione, G. Daniel, J.-M. Martinez, A. Bursuc, G. Franchi, *Packed-Ensembles for Efficient Uncertainty Estimation*, ICLR 2023.

---

## Auteur

**Aymeric Dubois** — Ingénieur aéronautique, spécialisation en construction de modèles de Machine Learning.
Projet réalisé en décembre 2026 dans le cadre d'une candidature au Mastère Spécialisé IA de l'Institut Polytechnique de Paris.
