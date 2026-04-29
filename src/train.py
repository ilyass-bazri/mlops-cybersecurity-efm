import json
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from src.config import MODEL_PATH, METRICS_PATH, RANDOM_STATE
from src.preprocessing import preprocess_data


def evaluate_model(model, X_test, y_test) -> dict:
    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
    }


def train_models():
    X_train, X_test, y_train, y_test, _ = preprocess_data()

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=120,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "LinearSVM": LinearSVC(
            random_state=RANDOM_STATE,
            max_iter=5000,
        ),
    }

    mlflow.set_experiment("nsl-kdd-cybersecurity-mlops")

    best_model = None
    best_model_name = None
    best_metrics = None
    best_f1 = 0

    for model_name, model in models.items():
        print(f"\nTraining model: {model_name}")

        with mlflow.start_run(run_name=model_name):
            model.fit(X_train, y_train)

            metrics = evaluate_model(model, X_test, y_test)

            mlflow.log_param("model_name", model_name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, model_name)

            print(f"{model_name} metrics:")
            for key, value in metrics.items():
                print(f"{key}: {value:.4f}")

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model = model
                best_model_name = model_name
                best_metrics = metrics

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    final_results = {
        "best_model": best_model_name,
        "metrics": best_metrics,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=4)

    print("\nBest model saved successfully.")
    print("Best model:", best_model_name)
    print("Saved to:", MODEL_PATH)


if __name__ == "__main__":
    train_models()