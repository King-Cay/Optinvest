# Cahier des Charges & Architecture : Moteur d'Allocation d'Actifs sous Contraintes de Cardinalité et Coûts Non-Convexes (HPC-Quant)

---

## 1. Contexte, Philosophie et Enjeux Métier

### 1.1 Le Problème Industriel
Dans la gestion d'actifs quantitative (*Quantitative Asset Management*), la théorie moderne du portefeuille de Markowitz (1952) souffre de trois limites majeures lorsqu'elle est confrontée à la réalité d'une salle de marché :
1. **Dispersion irréaliste des poids :** Une optimisation moyenne-variance classique sur un univers de $N = 500$ actions (ex. S&P 500) alloue souvent des fractions infimes ($0.02\%$) sur des centaines de lignes, générant des frais de courtage prohibitifs et une complexité opérationnelle ingérable.
2. **Instabilité de la matrice de covariance ("Markowitz Curse") :** La matrice de covariance historique $\Sigma$ est extrêmement bruitée lorsque le nombre d'actifs $N$ approche la taille de la fenêtre temporelle $T$. L'inverser amplifie les erreurs d'estimation et dégrade fortement les performances hors-échantillon (*out-of-sample*).
3. **Coûts de marché non-linéaires et mesures de risque asymétriques :** Les coûts de transaction réels comportent des seuils fixes, un impact de marché non-linéaire (loi en racine carrée du volume) et les gérants cherchent à contrôler le risque de perte extrême (*CVaR* / *Maximum Drawdown*) plutôt que la seule variance symétrique.

### 1.2 Positionnement du Projet : « Predict-then-Optimize »
Ce projet implémente un pipeline **Predict-then-Optimize** complet et rigoureux :
* **Volet Statistique & Machine Learning (Python) :** Prédire le **risque futur** (volatilités conditionnelles et structure de corrélation garantie semi-définie positive) plutôt que de tenter l'exercice illusoire de prédire des prix absolus sur des séries non-stationnaires.
* **Volet Optimisation Combinatoire & HPC (C++20) :** Sélectionner un sous-ensemble strict d'exactement $k$ actifs parmi $N$ (contrainte de cardinalité $L_0$) et calculer leurs pondérations optimales sous une fonction de coût réaliste (non-convexe), suffisamment rapidement pour permettre un backtest *walk-forward* quotidien sur 10 ans d'historique.

---

## 2. Formulation Mathématique et Choix Méthodologiques

### 2.1 Pourquoi une Méta-Heuristique en C++ plutôt qu'un Solveur MIQP (Gurobi/CPLEX) ?
> **Question clé d'architecture :** *Si l'on optimise uniquement la variance quadratique $\mathbf{w}^T \Sigma \mathbf{w}$ avec une contrainte de cardinalité $\|\mathbf{w}\|_0 \le k$, le problème est un MIQP (Mixed-Integer Quadratic Program). Pourquoi ne pas simplement appeler Gurobi ou SCIP ?*

**Justification du choix :**
Un solveur MIQP par *Branch-and-Bound* repose sur la **convexité** de la relaxation continue du problème. Or, dès que l'on introduit des règles métiers réalistes, la fonction objectif perd sa nature quadratique convexe :
1. **Maximisation directe du Ratio de Sharpe ou Sortino** (fraction non-linéaire).
2. **Coûts de transaction réalistes (Turnover + Impact de marché) :**
   $$\text{Cost}(\mathbf{w}, \mathbf{w}_{\text{prev}}) = \sum_{i=1}^{N} c_{\text{fix}} \cdot \mathbb{I}(|w_i - w_{\text{prev}, i}| > \epsilon) + c_{\text{lin}} |w_i - w_{\text{prev}, i}| + c_{\text{impact}} |w_i - w_{\text{prev}, i}|^{3/2}$$
3. **Pénalisation du risque extrême (CVaR empirique)** calculée sur des scénarios historiques ou Monte-Carlo.

Face à cette fonction objectif **non-convexe, discontinue et combinatoire** ($\binom{N}{k}$ sous-ensembles possibles, soit $\approx 2.6 \times 10^{35}$ combinaisons pour $N=500, k=20$), les solveurs analytiques et MIQP classiques échouent ou explosent en temps de calcul. L'utilisation d'une **méta-heuristique hybride codée en C++ natif** devient alors mathématiquement et industriellement indispensable.

### 2.2 Formulation du Problème d'Optimisation
Soit un univers de $N$ actifs, un vecteur de rendements espérés (ou signaux de *momentum*/facteurs) $\boldsymbol{\mu} \in \mathbb{R}^N$, et une matrice de covariance prédite $\hat{\Sigma} \in \mathbb{R}^{N \times N}$ symétrique définie positive ($\hat{\Sigma} \succ 0$).

On introduit le vecteur binaire de sélection $\mathbf{z} \in \{0, 1\}^N$ et le vecteur de poids continus $\mathbf{w} \in \mathbb{R}^N$. On cherche à minimiser la fonction d'énergie (coût) :

$$\min_{\mathbf{z}, \mathbf{w}} \quad E(\mathbf{z}, \mathbf{w}) = \frac{1}{2} \mathbf{w}^T \hat{\Sigma} \mathbf{w} - \lambda \boldsymbol{\mu}^T \mathbf{w} + \gamma \, \text{CVaR}_{\alpha}(\mathbf{w}) + \text{Cost}(\mathbf{w}, \mathbf{w}_{\text{prev}})$$

**Sous les contraintes strictes :**
* **Cardinalité ($L_0$) :** $\sum_{i=1}^{N} z_i = k$ (exactement $k$ actifs sélectionnés).
* **Budget :** $\sum_{i=1}^{N} w_i = 1$ (portefeuille totalement investi, *long-only*).
* **Bornes d'exposition (*Buy-in threshold* & *Cap*) :** Pour tout actif $i$,
  $$z_i \cdot l_{\min} \le w_i \le z_i \cdot u_{\max}$$
  *(Si $z_i = 0$, alors $w_i = 0$. Si $z_i = 1$, le poids doit être au moins $l_{\min}$, ex. $1\%$, pour éviter les micro-lignes, et au plus $u_{\max}$, ex. $15\%$, pour imposer la diversification).*

---

## 3. Focus Pédagogique & Technique : Optimisation Combinatoire et HPC

Cette section détaille le fonctionnement interne du moteur C++ pour expliquer clairement comment on résout le problème combinatoire et pourquoi le C++ apporte un gain de performance massif (*speedup* de $50\times$ à $200\times$ par rapport à Python).

### 3.1 Comment fonctionne l'Optimisation Combinatoire Hybride (Matheuristique) ?
Une erreur fréquente consiste à essayer de faire varier aléatoirement les binaires $\mathbf{z}$ **et** les poids continus $\mathbf{w}$ en même temps : l'espace de recherche est trop vaste et l'algorithme ne converge jamais.

La méthode de l'état de l'art (Chang et al., 2000 ; Crama & Schyns, 2003) repose sur une **décomposition Maître / Esclave (Two-Stage Decomposition)** :

```mermaid
flowchart LR
    A["Niveau Maître (Discret)<br/>Recuit Simulé / Recherche Tabou<br/>Choisit le sous-ensemble S de k actifs"] -->|"Sous-matrice k x k<br/>(ex: 20x20 au lieu de 500x500)"| B["Niveau Esclave (Continu)<br/>Solveur rapide sur les k actifs<br/>Coordinate Descent / Frank-Wolfe"]
    B -->|"Retourne les poids optimaux w*<br/>et le score d'énergie E(S)"| A
```

1. **Le Niveau Maître (Combinatoire) explore uniquement le choix des $k$ actifs :**
   - On maintient un ensemble actif $S \subset \{1, \dots, N\}$ de taille $|S| = k$.
   - À chaque itération, on génère un **voisin** $S'$ en effectuant un **Swap $(1, 1)$** : on retire un actif $i_{\text{out}} \in S$ et on le remplace par un actif $i_{\text{in}} \notin S$. La contrainte $\sum z_i = k$ est ainsi **toujours respectée par construction**.
   - **Recuit Simulé (*Simulated Annealing*) :**
     - Si le nouveau sous-ensemble $S'$ est meilleur ($\Delta E = E(S') - E(S) < 0$), on l'accepte toujours.
     - S'il est moins bon ($\Delta E \ge 0$), on l'accepte avec une probabilité de Metropolis $P = \exp\left(-\frac{\Delta E}{T}\right)$, où la température $T$ décroît géométriquement ($T_{t+1} = \alpha T_t$ avec $\alpha \approx 0.995$). Cela permet de **s'échapper des minima locaux**.
   - **Liste Tabou (Mémoire à court terme) :** Pour éviter que le Recuit Simulé ne perde du temps à inverser immédiatement un swap récent, on interdit de réintroduire un actif sorti pendant les $\tau$ prochaines itérations (hybridation *Tabu-Simulated Annealing*).

2. **Le Niveau Esclave (Sous-problème continu réduit de taille $k \times k$) :**
   - Une fois les $k$ actifs fixés (ex. $k=20$), la matrice $500 \times 500$ n'a plus besoin d'être manipulée ! On travaille uniquement sur la **sous-matrice extraite $\hat{\Sigma}_{S,S}$ de taille $20 \times 20$**.
   - Optimiser les poids continus sur seulement $20$ actifs par descente de coordonnées projetée (*Projected Coordinate Descent*) ne prend que quelques microsecondes en C++.

### 3.2 Astuce Algorithmique Majeure : L'Évaluation Incrémentale ($\Delta$-Evaluation) en $O(k)$
Si l'on recalcule naïvement la variance $\mathbf{w}^T \Sigma \mathbf{w}$ de zéro à chaque itération sur $k$ actifs, cela coûte $O(k^2)$ opérations flottantes.
Or, lors d'un swap où seul l'actif $i_{\text{out}}$ est remplacé par $i_{\text{in}}$ (ou lorsqu'un poids $w_p$ change de $\delta$), la nouvelle variance se met à jour en **temps linéaire $O(k)$** grâce à la symétrie de $\Sigma$ :
$$\Delta (\mathbf{w}^T \Sigma \mathbf{w}) = 2 \delta \sum_{j \in S} \Sigma_{p, j} w_j + \delta^2 \Sigma_{p, p}$$
Passer d'une complexité $O(k^2)$ à $O(k)$ au cœur de la boucle interne multiplie immédiatement la vitesse du moteur par un facteur $10$ à $20$.

### 3.3 Pourquoi le HPC en C++20 est critique (Les 4 Piliers du Speedup)
En Python pur, évaluer $100\,000$ portefeuilles par jour sur $2\,520$ jours de bourse ($10$ ans) représente **$252$ millions d'évaluations**, ce qui prendrait plusieurs heures ou jours. En C++20, cela prend quelques secondes grâce à 4 mécanismes bas niveau :

1. **Contiguïté Mémoire et Localité du Cache CPU (L1/L2) :**
   - En Python, une liste de listes disperse des pointeurs `PyObject` partout dans la RAM (*Cache Misses* constants, chaque accès RAM coûte $\sim 100$ cycles CPU).
   - En C++, la matrice de covariance $\Sigma$ est stockée dans un **unique bloc mémoire contigu 1D** (`std::vector<double>` de taille $N \times N$ aligné sur 64 octets, indexé par `i * N + j`). Le tableau tient intégralement dans le **Cache L2/L3 du processeur** ($\approx 2\text{ Mo}$ pour $N=500$ en `double`), réduisant le temps d'accès mémoire à quelques cycles.
   - **Zéro allocation dynamique dans la boucle chaude (*Hot Loop*) :** Tous les buffers de travail ($\mathbf{w}$, sous-matrices $k \times k$, états RNG) sont pré-alloués une seule fois au démarrage (*Zero-Allocation Loop*).

2. **Vectorisation SIMD (AVX2 / AVX-512) :**
   - Un cœur CPU moderne possède des registres vectoriels de 256 bits (AVX2) ou 512 bits (AVX-512) capables d'additionner ou multiplier **4 à 8 nombres `double` en une seule instruction d'horloge** (*Single Instruction, Multiple Data*).
   - En utilisant les flags de compilation `-O3 -march=native -ffast-math` et le mot-clé `__restrict__` (ou la bibliothèque `Eigen` qui génère automatiquement les intrinsics AVX), le produit scalaire $\sum_{j=1}^k \Sigma_{i,j} w_j$ est vectorisé matériellement.

3. **Parallélisme Multi-Threads via OpenMP (`#pragma omp parallel for`) :**
   - Pour éviter de tomber dans un minimum local et exploiter tous les cœurs du processeur, on lance **$M$ chaînes de Recuit Simulé indépendantes en parallèle** (*Multi-Start Simulated Annealing* ou *Parallel Tempering*) sur les différents cœurs physiques via **OpenMP**.
   - Chaque thread possède son propre générateur pseudo-aléatoire rapide (`std::mt19937_64` ou `Xoshiro256++`) sans aucun verrou (*lock-free*), évitant toute contention entre les cœurs.

4. **Interopérabilité Zero-Copy et Libération du GIL (`pybind11`) :**
   - Via le **Buffer Protocol** de `pybind11` (`py::array_t<double, py::array::c_style>`), le moteur C++ lit directement le pointeur mémoire du tableau `NumPy` créé en Python, **sans copier la matrice**.
   - L'instruction `py::gil_scoped_release release;` désactive le *Global Interpreter Lock* de Python dès l'entrée dans la fonction C++, autorisant OpenMP à utiliser 100 % des cœurs CPU.

---

## 4. Volet Statistique & Machine Learning : Estimation Robuste du Risque

### 4.1 Pourquoi ne PAS utiliser un gros Transformer (TFT) sur la matrice brute ?
Prédire directement les $\frac{N(N+1)}{2}$ coefficients d'une matrice de covariance avec un réseau de neurones profond standard présente deux défauts rédhibitoires :
1. **Explosion dimensionnelle :** Pour $N=500$, il y a $125\,250$ sorties à prédire simultanément avec très peu d'historique quotidien ($T \approx 2500$ jours), ce qui garantit un sur-apprentissage (*overfitting*) massif.
2. **Perte de la définie-positivité (PSD) :** Une matrice prédite terme à terme n'a aucune garantie mathématique d'avoir des valeurs propres strictement positives ($\mathbf{w}^T \hat{\Sigma} \mathbf{w}$ pourrait devenir négatif, faisant diverger l'optimiseur).

### 4.2 L'Architecture Retenue : Décomposition Volatilité ML + Corrélation Shrinkée (DCC / Ledoit-Wolf)
On sépare mathématiquement la matrice de covariance $\hat{\Sigma}_t$ en deux composantes via la décomposition :
$$\hat{\Sigma}_t = \mathbf{D}_t \, \mathbf{R}_t \, \mathbf{D}_t$$
où :
* $\mathbf{D}_t = \text{diag}(\hat{\sigma}_{1,t}, \dots, \hat{\sigma}_{N,t})$ est la matrice diagonale des **volatilités futures prédites à l'horizon $h$**.
  - **Modèle ML :** Un réseau séquentiel léger (GRU / TCN ou Temporal Fusion Transformer univarié partagé sur l'ensemble des actifs avec encodage sectoriel) entraîné avec une fonction de perte **QLIKE** ou **Log-MSE** sur la volatilité réalisée (Estimateur de Parkinson / Garman-Klass basé sur les prix *High-Low-Open-Close*, beaucoup moins bruité que le simple *Close-to-Close*).
* $\mathbf{R}_t$ est la **matrice de corrélation débruitée** par l'estimateur de **Ledoit-Wolf Non-Linéaire / Constant Correlation Shrinkage** (ou nettoyage spectral par la théorie des matrices aléatoires — *Marchenko-Pastur*).

**Avantage décisif :** Par construction algébrique, si $\hat{\sigma}_{i,t} > 0$ (garanti par une activation `Softplus` ou `exp` en sortie du réseau) et que $\mathbf{R}_t \succ 0$ (garanti par le *shrinkage* de Ledoit-Wolf), alors **$\hat{\Sigma}_t$ est mathématiquement garantie symétrique définie positive à 100 %**, tout en tirant parti de la puissance non-linéaire du Deep Learning sur la dynamique de volatilité.

---

## 5. Stack Technique et Justification des Choix

Chaque outil est choisi pour une raison d'ingénierie précise, sans sur-ingénierie :

| Composant | Technologie Choisie | Pourquoi ce choix plutôt qu'un autre ? |
| :--- | :--- | :--- |
| **Manipulation de Séries Temporelles** | `Polars` & `PyArrow` | **Pourquoi pas `Pydantic` sur les données de marché ?** `Pydantic` valide objet par objet en Python et ralentit l'ingestion de millions de lignes OHLCV d'un facteur $50\times$. `Polars` est écrit en Rust, multithreadé, vectorisé, et garantit un typage strict sur colonnes Arrow. |
| **Configuration & API Contrats** | `Pydantic v2` | Utilisé **uniquement là où il excelle** : validation stricte des hyperparamètres du backtest, des contraintes métiers ($k, l_{\min}, u_{\max}$, frais) et des payloads d'entrée/sortie. |
| **Modélisation Prédictive (Risque)** | `TensorFlow 2` / `Keras` + `Scikit-Learn` | `TensorFlow/Keras` permet de compiler le graphe d'inférence via `@tf.function` (XLA) et de définir proprement la perte financière personnalisée `QLIKE` avec activation `softplus`. `Scikit-Learn` fournit l'implémentation de référence de `LedoitWolf`. |
| **Moteur d'Optimisation HPC** | `C++20` + `Eigen` + `OpenMP` | `Eigen` permet des opérations matricielles avec vectorisation SIMD (AVX2) sans coût d'abstraction (*Expression Templates*). `OpenMP` parallélise le Recuit Simulé multi-départs en quelques directives. |
| **Pont Python $\leftrightarrow$ C++** | `pybind11` + `CMake` | Standard de l'industrie (utilisé par PyTorch et SciPy). Permet le passage de tableaux `NumPy` en *zero-copy* et la gestion propre de la libération du GIL. |
| **Qualité, Tests & Profiling** | `pytest`, `GoogleTest`, `benchmark` | Validation unitaire de la non-fuite de données (*no look-ahead bias*), tests C++ d'intégrité mémoire (`AddressSanitizer` / `Valgrind`) et benchmarks reproductibles. |

---

## 6. Protocole de Validation Scientifique et Benchmarks (Anti-Bullshit)

Pour démontrer la valeur réelle du projet face à un recruteur technique ou un Quant, le projet inclut deux bancs d'essai objectifs :

### 6.1 Benchmark Computationnel (Preuve HPC)
Mesure du temps d'exécution moyen (en millisecondes) pour une réallocation complète ($N = 500$ actifs, $k = 20$, $50\,000$ itérations de Recuit Simulé) à travers 4 implémentations :
1. **Baseline 1 — Python Pur :** Boucles natives Python (attendu : $\sim 15\,000\text{ ms}$).
2. **Baseline 2 — Python + NumPy :** Opérations matricielles vectorisées mais boucle de contrôle en Python (attendu : $\sim 1\,200\text{ ms}$).
3. **Moteur C++20 Monothread (SIMD + $\Delta$-Evaluation $O(k)$) :** (attendu : $\sim 15\text{ ms}$).
4. **Moteur C++20 Multi-Thread (OpenMP 8 threads, GIL libéré) :** Exploration de $8\times$ plus de trajectoires dans le même budget temps (attendu : **Speedup $> 100\times$ vs NumPy** et **$> 1000\times$ vs Python pur**).

### 6.2 Backtest Financier *Walk-Forward* Strict (Sans Look-Ahead Bias)
Sur 10 ans de données quotidiennes avec coûts de transaction réalistes ($10\text{ bps}$ par ordre + coût fixe par ligne), comparaison rigoureuse de 4 stratégies sur les métriques **Ratio de Sharpe net de frais**, **Maximum Drawdown**, **Calmar Ratio** et **Turnover annuel** :
1. **Portefeuille Équipondéré ($1/N$ sur les $N$ actifs) :** La baseline universelle en finance (DeMiguel et al., 2009), très coûteuse en frais de transaction lorsque $N$ est grand.
2. **Markowitz Classique (Covariance historique + Sélection naïve des $k$ plus gros poids) :** Montre la sous-optimalité de la troncature *a posteriori*.
3. **Covariance Ledoit-Wolf + Solveur C++ ($k$ actifs) :** Isoler l'apport du solveur combinatoire C++.
4. **Pipeline Complet (Volatilité ML + Corrélation Ledoit-Wolf + Solveur C++ Non-Convexe) :** Valider l'apport marginal du Machine Learning sur la réduction du *Drawdown* hors-échantillon.

---

## 7. Architecture du Dépôt Cible

```text
optinviset/
├── CMakeLists.txt                  # Configuration de compilation C++20, OpenMP, AVX2 et Pybind11
├── pyproject.toml                  # Packaging Python moderne (scikit-build-core / pip install -e .)
├── cpp_engine/                     # Cœur algorithmique HPC en C++20
│   ├── include/
│   │   ├── portfolio_state.hpp     # Structure mémoire contiguë et delta-évaluation O(k)
│   │   ├── cost_function.hpp       # Variance, CVaR et coûts de transaction non-convexes
│   │   ├── simulated_annealing.hpp # Méta-heuristique hybride (Recuit Simulé + Liste Tabou)
│   │   └── subproblem_solver.hpp   # Descente de coordonnées projetée sur sous-matrice k x k
│   ├── src/
│   │   └── bindings.cpp            # Interface Pybind11 Zero-Copy + libération du GIL
│   └── benchmarks/                 # Micro-benchmarks C++
├── src/optinviset/                 # Pipeline Python (Data, ML, Backtest)
│   ├── config.py                   # Schémas de validation Pydantic v2
│   ├── data/
│   │   └── loader.py               # Ingestion Polars et calcul des estimateurs High-Low (Parkinson)
│   ├── risk_model/
│   │   ├── volatility_net.py       # Modèle Deep Learning (GRU/TCN) avec perte QLIKE
│   │   └── covariance.py           # Assemblage D_t * R_t * D_t (Garantie PSD + Ledoit-Wolf)
│   ├── backtest/
│   │   └── walk_forward.py         # Moteur de backtest séquentiel strict sans fuite temporelle
│   └── baselines/
│       └── reference_models.py     # Stratégies 1/N, Markowitz naïf et solveur Python de référence
└── tests/                          # Tests unitaires (pytest) : vérification PSD, contraintes et speedup
```
