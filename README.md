# OptInviset — Moteur d'Allocation d'Actifs sous Contraintes de Cardinalité (HPC-Quant)

Pipeline **Predict-then-Optimize** combinant l'estimation statistique et par Deep Learning du risque financier (**Python / TensorFlow / Keras**) avec un moteur d'optimisation combinatoire haute performance (**C++20 / OpenMP / SIMD / Pybind11**).

---

## Objectif du Projet

Sélectionner et pondérer de manière optimale un sous-ensemble strict de $k$ actifs parmi un univers de $N$ titres (contrainte de cardinalité $L_0$) sous des coûts et contraintes de marché réalistes (non-convexes), tout en garantissant une vitesse d'exécution compatible avec un backtest *walk-forward* quotidien sur 10 ans d'historique.

---

## Suivi des Grandes Avancées (Roadmap)

### Phase 1 — Socle de Données & Baselines
- [ ] **Collecte & Ingestion des Données :** Acquisition d'un univers d'actifs historique (OHLCV) et mise en place du pipeline de préparation (`Polars`).
- [ ] **Indicateurs Historiques :** Calcul des rendements (arithmétiques et logarithmiques) et des estimateurs de volatilité historique / intra-journalière.
- [ ] **Stratégies de Référence (Baselines) :** Implémentation du portefeuille équipondéré ($1/N$) et d'un Markowitz classique pour servir de point de comparaison.

### Phase 2 — Prototypage Algorithmique de l'Optimiseur
- [ ] **Modélisation Mathématique :** Définition de la fonction de coût (risque, rendement, frais de transaction) et des contraintes ($k$ actifs, bornes $[l_{\min}, u_{\max}]$).
- [ ] **Prototype Python :** Implémentation de la méta-heuristique (décomposition Maître/Esclave et évaluation incrémentale) sur un échantillon réduit.
- [ ] **Validation Algorithmique :** Vérification de la convergence et du respect strict des contraintes sur des jeux de test connus.

### Phase 3 — Moteur C++ Haute Performance (HPC)
- [ ] **Architecture C++20 Contiguë :** Implémentation de l'état du portefeuille sans allocation dynamique dans la boucle critique (*Zero-Allocation Hot Loop*).
- [ ] **Parallélisation & Vectorisation :** Intégration du multi-threading (`OpenMP`) et de la vectorisation (`SIMD` / `Eigen`).
- [ ] **Pont Python / C++ (`pybind11` & `CMake`) :** Exposition du moteur en *Zero-Copy* avec libération du GIL.
- [ ] **Benchmark de Performance :** Mesure officielle du *speedup* (Python pur vs NumPy vs C++ monothread vs C++ multi-thread).

### Phase 4 — Modélisation Prédictive du Risque (Statistique & Deep Learning)
- [ ] **Régularisation Statistique :** Implémentation du débruitage de la matrice de corrélation (*Ledoit-Wolf Shrinkage* / filtrage spectral).
- [ ] **Réseau de Prédiction de Volatilité (`TensorFlow` / `Keras`) :** Création du pipeline temporel sans fuite (`tf.data`) et entraînement avec la fonction de perte personnalisée `QLIKE`.
- [ ] **Assemblage de la Matrice $\hat{\Sigma}_t = \mathbf{D}_t \mathbf{R}_t \mathbf{D}_t$ :** Vérification systématique de la définie-positivité (PSD).

### Phase 5 — Backtest *Walk-Forward* & Analyse Finale
- [ ] **Moteur de Simulation Temporelle :** Exécution séquentielle stricte sans *look-ahead bias* avec prise en compte du *turnover* et des frais de transaction.
- [ ] **Évaluation Comparative :** Analyse des métriques hors-échantillon (Ratio de Sharpe net, *Maximum Drawdown*, *Calmar Ratio*, *Turnover*).
- [ ] **Documentation & Synthèse des Résultats :** Publication des graphiques de performance et des conclusions d'ingénierie.

---

## Architecture du Dépôt

```text
optinviset/
├── README.md                              # Présentation et suivi d'avancement
├── projet.md                              # Vue d'ensemble haut niveau & roadmap
├── cahier_des_charges_hpc_quant.md        # Spécifications techniques et mathématiques détaillées
├── guide_competences_et_litterature.md    # Guide théorique, du C au C++20, Keras et bibliographie
├── CMakeLists.txt                         # Configuration de build C++20 / Pybind11 / OpenMP
├── pyproject.toml                         # Configuration du package Python
├── cpp_engine/                            # Solveur combinatoire natif en C++20
├── src/                                   # Pipeline Python (Données, Risque ML, Backtest)
├── tests/                                 # Tests unitaires et validation d'intégrité
├── data/dataset                           #répertoire contenant les donnéesdes entreprises du S&P500
└── notebooks/                             # Exploration, benchmarks et visualisation
```

---

## Documentation Interne

* [Vue d'ensemble & Roadmap générale (`projet.md`)](./docs/projet.md)
* [Cahier des charges & Architecture détaillée (`cahier_des_charges_hpc_quant.md`)](./docs/cahier_des_charges_hpc_quant.md)
