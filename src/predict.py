import joblib
import pandas as pd

from src.config import MODEL_PATH, PREPROCESSOR_PATH


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


def predict_single(input_data: dict) -> dict:
    model, preprocessor = load_artifacts()

    df = pd.DataFrame([input_data])
    processed_data = preprocessor.transform(df)

    prediction = int(model.predict(processed_data)[0])
    label = "attack" if prediction == 1 else "normal"

    return {
        "prediction": prediction,
        "label": label,
    }