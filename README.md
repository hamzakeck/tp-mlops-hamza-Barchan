# TP1 MLOps – Recommender Baseline

Projet MLOps illustrant le chargement des données, le prétraitement, l'entraînement d'un modèle de recommandation et le suivi des expériences avec MLflow.

## Structure

- `src/data/load_data.py` : chargement et nettoyage des données MovieLens.
- `src/models/train.py` : entraînement du baseline, calcul du RMSE et génération des artefacts.
- `configs/config.yaml` : chemins des données, paramètres d'entraînement et de service.
- `models/` : modèle `recommender.pkl` et métriques `metrics.json`.
- `data/raw/`, `data/processed/` : données source et données préparées.
- `tests/` : emplacements prévus pour les tests unitaires et d'intégration.

## Installation

Depuis la racine du projet :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Préparation des données

Le projet contient `data/raw/ml-1m.zip`. Lancez le prétraitement :

```bash
python src/data/load_data.py
```

Cette commande supprime les doublons `user_id/movie_id`, normalise les notes entre `0` et `1`, puis crée `data/processed/ratings_clean.csv`.

## Entraînement

```bash
python src/models/train.py
```

Le programme :

- sépare les données en ensembles d'entraînement et de test ;
- calcule la moyenne des notes normalisées par film ;
- calcule la RMSE sur le jeu de test ;
- sauvegarde le modèle dans `models/recommender.pkl` ;
- sauvegarde la métrique dans `models/metrics.json` ;
- enregistre la métrique et les paramètres dans une expérience MLflow `recommender-baseline`.

## Suivi MLflow

Depuis la racine du projet :

```bash
mlflow ui
```

Puis ouvrez <http://127.0.0.1:5000>.
