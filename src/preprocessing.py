import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from src.config import PREPROCESSOR_PATH
from src.data_loader import load_nsl_kdd


TARGET_COLUMN = "label"
DROP_COLUMNS = ["difficulty"]


def create_binary_target(label: str) -> int:
    """
    Convert NSL-KDD labels into binary classes:
    0 = normal traffic
    1 = attack traffic
    """
    return 0 if label == "normal" else 1


def preprocess_data():
    """
    Load NSL-KDD dataset, clean it, encode categorical columns,
    scale numerical columns, and save the fitted preprocessor.
    """
    train_df, test_df = load_nsl_kdd()

    train_df = train_df.drop(columns=DROP_COLUMNS)
    test_df = test_df.drop(columns=DROP_COLUMNS)

    y_train = train_df[TARGET_COLUMN].apply(create_binary_target)
    y_test = test_df[TARGET_COLUMN].apply(create_binary_target)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    X_test = test_df.drop(columns=[TARGET_COLUMN])

    categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()
    numerical_features = X_train.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numerical", StandardScaler(), numerical_features),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data()

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train distribution:")
    print(y_train.value_counts())
    print("y_test distribution:")
    print(y_test.value_counts())