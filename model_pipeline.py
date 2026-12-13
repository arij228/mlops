import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Configure MLflow tracking URI and experiment
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Churn_Prediction_MLOps"


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def prepare_data(filepath: str = "Churn_Modelling.csv", test_size: float = 0.2, random_state: int = 42):
    df = pd.read_csv(filepath)
    drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_model(X_train, y_train, n_estimators: int = 100, max_depth: int | None = None, random_state: int = 42):
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X_train.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                ),
            ),
        ]
    )

    clf.fit(X_train, y_train)
    return clf


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }


def save_model(model, filepath: str = "model.joblib"):
    joblib.dump(model, filepath)


def load_model(filepath: str = "model.joblib"):
    return joblib.load(filepath)


def run_tracked_experiment(
    filepath: str = "Churn_Modelling.csv",
    model_path: str = "model.joblib",
    n_estimators: int = 100,
    max_depth: int | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
):
    setup_mlflow()
    X_train, X_test, y_train, y_test = prepare_data(
        filepath=filepath, test_size=test_size, random_state=random_state
    )

    with mlflow.start_run(run_name=f"RF_est{n_estimators}_depth{max_depth}"):
        # 1. Log hyperparameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("num_features", X_train.shape[1])

        # 2. Train & save locally
        model = train_model(
            X_train,
            y_train,
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        save_model(model, filepath=model_path)

        # 3. Evaluate & log metrics
        metrics = evaluate_model(model, X_test, y_test)
        for metric_name, metric_val in metrics.items():
            mlflow.log_metric(metric_name, metric_val)

        # 4. Log model and artifact to MLflow
        mlflow.sklearn.log_model(sk_model=model, name="random_forest_model", skops_trusted_types=["sklearn.tree._tree.Tree"])
        if os.path.exists(model_path):
            mlflow.log_artifact(model_path, artifact_path="serialized_model")

        return model, metrics
