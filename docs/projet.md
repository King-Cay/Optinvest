# Vue d'Ensemble du Projet : Architecture & Roadmap

Ce document présente la trajectoire globale et les grandes briques du projet, sans imposer d'implémentation figée afin de laisser une liberté totale sur les choix algorithmiques et techniques.

---

## 1. Architecture Globale (En Grandes Lignes)

Le système s'articule autour de **quatre grandes zones indépendantes** qui communiquent de manière séquentielle :

```mermaid
flowchart LR
    A["1. Données & Préparation<br/>(Python)"] --> B["2. Estimation du Risque<br/>(Statistique & Deep Learning)"]
    B --> C["3. Moteur d'Optimisation<br/>(C++ Natif / HPC)"]
    C --> D["4. Évaluation & Backtest<br/>(Python)"]
```

1. **Brique Données :** Récupération, nettoyage et transformation des historiques de marché en séries temporelles exploitables.
2. **Brique Prédiction du Risque :** Modélisation de l'incertitude future (volatilités et corrélations entre actifs) pour produire une structure de risque propre et mathématiquement valide.
3. **Brique Optimisation (Cœur HPC) :** Exploration rapide de l'espace des portefeuilles possibles en C++ pour sélectionner un nombre restreint d'actifs et répartir le capital selon les règles métiers.
4. **Brique Simulation & Validation :** Déroulement historique (*backtest*) comparant l'approche globale à des stratégies de référence simples, tant sur le plan financier que sur la vitesse de calcul.

### Structure générale indicative
```text
optinviset/
├── cpp_engine/       # Le cœur de calcul rapide en C++ et son interface vers Python
├── src/              # Les modules Python (données, modèles de risque, simulation)
├── tests/            # Vérifications de cohérence et mesures de performance
└── notebooks/        # Exploration, visualisations et analyse des résultats
```

---

## 2. Roadmap en 5 Grandes Phases

### Phase 1 : Socle de Données & Premières Références
* Rassembler un univers d'actifs cohérent sur une période suffisamment longue.
* Mettre en place le pipeline de transformation des prix en indicateurs de rendement et de risque historique.
* Construire une ou deux stratégies naïves (sans ML ni C++) qui serviront de point de comparaison tout au long du projet.

### Phase 2 : Prototypage de l'Optimiseur (Logique Pure)
* Définir formellement la fonction objectif (ce que l'on cherche à maximiser ou minimiser) et les contraintes (nombre d'actifs, bornes).
* Maquetter une première version de l'algorithme de recherche en Python sur un petit échantillon pour valider son comportement et ses critères d'arrêt.

### Phase 3 : Passage à l'Échelle en C++ (HPC)
* Traduire et repenser le moteur de recherche en C++ pour supprimer les goulets d'étranglement.
* Connecter ce moteur au reste de l'environnement Python.
* Mesurer l'écart de performance brute entre le prototype initial et la version compilée.

### Phase 4 : Modélisation Prédictive du Risque (Deep Learning & Statistique)
* Concevoir et entraîner le modèle chargé d'anticiper l'évolution du risque à partir du passé.
* Combiner ces prédictions avec des méthodes statistiques classiques pour alimenter l'optimiseur avec des entrées robustes.

### Phase 5 : Assemblage, Backtest & Bilan
* Faire tourner la chaîne complète de bout en bout sur l'historique en respectant l'écoulement réel du temps.
* Analyser les résultats financiers (avec et sans frais) et documenter les compromis observés entre complexité, temps de calcul et performance.
