# Détection de Fraude à la Carte Bancaire - Pipeline MLOps

## Description
Ce projet implémente un pipeline industrialisé de détection d'anomalies bancaires.Il répond aux exigences de reproductibilité, de traçabilité des expériences (MLflow) et de conteneurisation (Docker).

Prérequis
- Python 3.13
- Docker 
- Git

## Structure du Dépôt
Le projet respecte l'organisation structuré comme suit :
- **data/** : Données `raw/` (source UCI) et `processed/` (après nettoyage). 
- **src/** : Code source modulaire. 
    - `data/` : Chargement et validation.
    - `preprocessing/` : Nettoyage et Standardisation.
    - `models/` : Entraînement des modèles.
    - `evaluation/` : Métriques et courbes comparatives.
- **test/** : Tests unitaires automatisés. 
- **docker/** : Dockerfile et configuration réseau.
- **config.yaml** : Configuration centralisée des hyperparamètres (Reproductibilité). 

## Données (Datasets)
Pour des raisons de performance et de limites de taille sur Git, les fichiers CSV ne sont pas inclus dans ce dépôt.

1. **Source** : Téléchargez le dataset "Credit Card Fraud Detection" sur Kaggle :  
   [Lien vers le Dataset Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. **Installation** : Une fois téléchargé, dézippez le fichier et placez `creditcard.csv` dans le dossier :  
   `data/raw/creditcard.csv`

## Installation et Exécution (One-Command)
Le projet est entièrement orchestré via Docker Compose pour garantir une exécution sur n'importe quelle machine. 

### 1. Lancer l'entraînement complet
Cette commande build l'image, lance le serveur MLflow et exécute les 3 modèles (Logistic, RF, XGBoost) : 
```bash
docker-compose up --build
```

### 2. Accéder au Tracking MLflow
Une fois le conteneur démarré, l'interface de suivi est accessible sur :  
**[http://localhost:5000](http://localhost:5000)** 

## Qualité Logicielle et CI/CD
Le pipeline d'intégration continue (`.gitlab-ci.yml`) automatise les étapes suivantes pour garantir l'intégrité du projet : 

* **Tests Unitaires** : Exécution de `pytest` sur la logique de nettoyage et de transformation des données. 
* **Qualité de code** : Vérification du formatage via **Black** et analyse statique avec **Flake8**. 
* **Data Quality Gate** : Validation automatique des données brutes avec blocage du pipeline en cas de corruption ou de dépassement des seuils de valeurs manquantes. 

## Résultats et Traçabilité
* **Métrique** : Utilisation de l'**AUPRC** (Precision-Recall AUC), métrique recommandée pour gérer le fort déséquilibre des classes (0,172% de fraudes). 
* **Artefacts** : Les matrices de confusion et les courbes PR comparatives sont journalisées automatiquement dans MLflow pour chaque run. 

## Équipe
 **Auteurs** : [Klein TENE] & [Dylan WAFO] 
