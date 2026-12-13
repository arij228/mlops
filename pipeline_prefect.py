import argparse
import os
import subprocess
import sys
import pandas as pd
from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    run_tracked_experiment,
)


# -------------------- TASKS --------------------

@task(name="Retrieve Code (Git Pull)")
def task_git_pull():
    logger = get_run_logger()
    logger.info("Pulling latest code from Git repository...")
    subprocess.run(["git", "pull", "origin", "main"], check=True)


@task(name="Install Dependencies")
def task_install():
    logger = get_run_logger()
    logger.info("Installing dependencies from requirements.txt...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)


@task(name="Code Formatting (Black)")
def task_format_code():
    logger = get_run_logger()
    logger.info("Checking/formatting Python code with black...")
    subprocess.run(
        [sys.executable, "-m", "black", "--line-length", "100", "model_pipeline.py", "main.py", "app.py", "test_pipeline.py"],
        check=True,
    )


@task(name="Code Quality (Flake8)")
def task_lint_code():
    logger = get_run_logger()
    logger.info("Running flake8 code quality checks...")
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", "model_pipeline.py", "main.py", "app.py", "test_pipeline.py"],
        check=True,
    )


@task(name="Code Security (Bandit)")
def task_security_check():
    logger = get_run_logger()
    logger.info("Running bandit security scan...")
    subprocess.run(
        [sys.executable, "-m", "bandit", "-ll", "model_pipeline.py", "main.py", "app.py"],
        check=True,
    )


@task(name="Run Unit Tests (Pytest)")
def task_unit_tests():
    logger = get_run_logger()
    logger.info("Running pytest unit tests...")
    subprocess.run([sys.executable, "-m", "pytest", "-v", "test_pipeline.py"], check=True)


@task(name="Prepare Data")
def task_prepare_data(data_path: str = "Churn_Modelling.csv"):
    logger = get_run_logger()
    logger.info(f"Preparing data from {data_path}...")
    return prepare_data(filepath=data_path)


@task(name="Train & Track Model (MLflow)")
def task_train_model(X_train, y_train, model_path: str = "model.joblib"):
    logger = get_run_logger()
    logger.info("Training RandomForest model and logging experiment to MLflow...")
    model, metrics = run_tracked_experiment(model_path=model_path)
    logger.info(f"MLflow logged metrics: {metrics}")
    return model


@task(name="Evaluate Model")
def task_evaluate_model(X_test, y_test, model_path: str = "model.joblib"):
    logger = get_run_logger()
    logger.info("Evaluating saved model...")
    model = load_model(filepath=model_path)
    return evaluate_model(model, X_test, y_test)


@task(name="Predict Sample")
def task_predict(data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"):
    logger = get_run_logger()
    model = load_model(filepath=model_path)
    df = pd.read_csv(data_path).head(5)
    drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname", "Exited"] if c in df.columns]
    preds = model.predict(df.drop(columns=drop_cols))
    logger.info(f"Sample predictions (first 5 rows): {preds.tolist()}")
    return preds.tolist()


@task(name="Clean Artifacts")
def task_clean(model_path: str = "model.joblib"):
    logger = get_run_logger()
    if os.path.exists(model_path):
        os.remove(model_path)
        logger.info(f"Removed {model_path}")
    else:
        logger.info("No model artifact to clean.")


@task(name="Launch FastAPI Server")
def task_launch_api(host: str = "0.0.0.0", port: int = 8000):
    logger = get_run_logger()
    logger.info(f"Starting Uvicorn server on http://{host}:{port} ...")
    subprocess.run([sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)], check=True)


# -------------------- FLOWS --------------------

@flow(name="install")
def install_flow():
    task_install()


@flow(name="code")
def code_quality_flow():
    task_format_code()
    task_lint_code()
    task_security_check()
    task_unit_tests()


@flow(name="prepare")
def prepare_flow(data_path: str = "Churn_Modelling.csv"):
    task_prepare_data(data_path)


@flow(name="train")
def train_flow(data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"):
    X_train, _, y_train, _ = task_prepare_data(data_path)
    task_train_model(X_train, y_train, model_path)


@flow(name="evaluate")
def evaluate_flow(data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"):
    _, X_test, _, y_test = task_prepare_data(data_path)
    task_evaluate_model(X_test, y_test, model_path)


@flow(name="predict")
def predict_flow(data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"):
    task_predict(data_path, model_path)


@flow(name="clean")
def clean_flow(model_path: str = "model.joblib"):
    task_clean(model_path)


@flow(name="api")
def api_flow():
    task_launch_api()


@task(name="Launch MLflow UI")
def task_launch_mlflow_ui(host: str = "0.0.0.0", port: int = 5000):
    logger = get_run_logger()
    logger.info(f"Starting MLflow UI on http://{host}:{port} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            host,
            "--port",
            str(port),
        ],
        check=True,
    )


@flow(name="mlflow")
def mlflow_ui_flow():
    task_launch_mlflow_ui()


@flow(name="all")
def all_flow(data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"):
    task_git_pull()
    task_install()
    task_format_code()
    task_lint_code()
    task_security_check()
    task_unit_tests()
    X_train, X_test, y_train, y_test = task_prepare_data(data_path)
    task_train_model(X_train, y_train, model_path)
    task_evaluate_model(X_test, y_test, model_path)
    task_predict(data_path, model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLOps Workshop 3 - Prefect Pipeline")
    parser.add_argument(
        "--flow",
        type=str,
        required=True,
        choices=["all", "install", "code", "prepare", "train", "evaluate", "predict", "clean", "api", "mlflow"],
        help="Name of the Prefect flow to run",
    )
    args = parser.parse_args()

    flows_map = {
        "all": all_flow,
        "install": install_flow,
        "code": code_quality_flow,
        "prepare": prepare_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "predict": predict_flow,
        "clean": clean_flow,
        "api": api_flow,
        "mlflow": mlflow_ui_flow,
    }
    flows_map[args.flow]()
