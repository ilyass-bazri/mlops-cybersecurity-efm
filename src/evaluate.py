import json
import joblib

from sklearn.metrics import classification_report, confusion_matrix

from src.config import MODEL_PATH, METRICS_PATH
from src.preprocessing import preprocess_data


def evaluate_saved_model():
    _, X_test, _, y_test, _ = preprocess_data()

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X_test)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["normal", "attack"]))

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    print("\nSaved Best Model Metrics:")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    evaluate_saved_model()