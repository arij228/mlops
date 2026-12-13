import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_data(
    filepath: str = "Churn_Modelling.csv",
    target_col: str = "Exited",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load the dataset, drop ID columns, and split into train and test sets."""
    df = pd.read_csv(filepath)
    drop_cols = [col for col in ["RowNumber", "CustomerId", "Surname"] if col in df.columns]
    df = df.drop(columns=drop_cols)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_model(X_train, y_train, n_estimators: int = 100, random_state: int = 42):
    """Build a preprocessing + classification pipeline and fit it on training data."""
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X_train.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=n_estimators, random_state=random_state),
            ),
        ]
    )

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model on the test set and print classification metrics."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "report": classification_report(y_test, y_pred, zero_division=0),
    }

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print("\nClassification Report:\n", metrics["report"])
    return metrics


def save_model(model, filepath: str = "model.joblib"):
    """Save the trained model to disk using joblib."""
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str = "model.joblib"):
    """Load a saved model from disk using joblib."""
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model
