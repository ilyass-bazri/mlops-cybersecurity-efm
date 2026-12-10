# Détection d'intrusions réseau : pipeline MLOps (NSL-KDD)

Projet académique (ISMAGI, module Machine Learning, 2025-2026). Pipeline MLOps complet : préparation des données, entraînement et comparaison de modèles, API de prédiction, conteneurisation, CI, monitoring et détection de dérive des données.

![Pipeline MLOps](docs/screenshots/pipeline.png)

## Résultats

Entraînement sur `KDDTrain+`, évaluation sur `KDDTest+` (jeux séparés). Le meilleur modèle, **XGBoost**, est sauvegardé dans `models/` ; ses métriques sont dans `models/metrics.json`.

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Random Forest | 78,00 % | 96,00 % | 63,00 % | 76,00 % |
| **XGBoost** | **78,60 %** | **96,79 %** | **64,54 %** | **77,44 %** |
| SVM linéaire | 75,00 % | 91,00 % | 62,00 % | 73,00 % |

Le rappel (64,5 %) est la limite principale : une partie des attaques du jeu de test n'est pas détectée.

## Technologies

| Rôle | Outils |
|---|---|
| Données et modèles | Python, pandas, scikit-learn, XGBoost |
| Suivi des expériences | MLflow |
| API | FastAPI (`/health`, `/predict`, `/metrics`), documentation Swagger sur `/docs` |
| Conteneurs | Docker, Docker Compose (API, Prometheus, Grafana) |
| Monitoring | Prometheus (métriques de l'API), Grafana, Evidently AI (dérive des données) |
| Tests et CI | pytest (4 tests : modèle et API), GitHub Actions |

![Documentation de l'API](docs/screenshots/api-docs.png)

## Structure

```
api/          API FastAPI
src/          chargement des données, prétraitement, entraînement, évaluation, prédiction
monitoring/   métriques Prometheus, rapport de dérive Evidently
models/       meilleur modèle, préprocesseur, métriques
tests/        tests pytest
.github/      workflow CI
```

## Lancer le projet

```bash
git clone https://github.com/ilyass-bazri/mlops-cybersecurity-efm.git
cd mlops-cybersecurity-efm
python -m venv venv && venv\Scripts\activate     # Windows
pip install -r requirements.txt

python -m src.preprocessing     # prépare les données
python -m src.train             # entraîne et compare les modèles
python -m src.evaluate          # évalue le meilleur modèle
pytest                          # lance les tests

docker compose up --build       # API :8000, Prometheus :9090, Grafana :3000
```

Les jeux de données `KDDTrain+.txt` et `KDDTest+.txt` (NSL-KDD) sont dans `data/raw/`.

## Détection de dérive

`python -m monitoring.drift_report` génère un rapport Evidently qui compare les données de référence aux données courantes.

![Rapport de dérive](docs/screenshots/derive-donnees.png)

## Limites

- Jeu de données ancien (NSL-KDD) : les résultats ne reflètent pas un trafic réseau actuel.
- Rappel limité (64,5 %) : une partie des attaques n'est pas détectée.
- Les tests sont peu nombreux (4) et la CI exécute uniquement `pytest`.
- Non déployé : le projet tourne en local avec Docker Compose.
