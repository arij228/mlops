import os
import pandas as pd
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, load_model


def test_pipeline_end_to_end(tmp_path):
    sample_df = pd.DataFrame(
        {
            "CreditScore": [600, 700, 500, 800, 650, 720],
            "Geography": ["France", "Spain", "Germany", "France", "Spain", "Germany"],
            "Gender": ["Male", "Female", "Male", "Female", "Male", "Female"],
            "Age": [40, 35, 50, 29, 45, 38],
            "Tenure": [3, 5, 2, 7, 4, 6],
            "Balance": [60000.0, 0.0, 120000.0, 50000.0, 80000.0, 0.0],
            "NumOfProducts": [2, 1, 1, 2, 2, 1],
            "HasCrCard": [1, 1, 0, 1, 1, 0],
            "IsActiveMember": [1, 0, 1, 1, 0, 1],
            "EstimatedSalary": [50000.0, 75000.0, 90000.0, 40000.0, 65000.0, 82000.0],
            "Exited": [0, 1, 1, 0, 0, 1],
        }
    )
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "test_model.joblib"
    sample_df.to_csv(csv_path, index=False)

    X_train, X_test, y_train, y_test = prepare_data(filepath=str(csv_path), test_size=0.33)
    model = train_model(X_train, y_train, n_estimators=10)
    save_model(model, filepath=str(model_path))

    assert os.path.exists(model_path)
    loaded = load_model(filepath=str(model_path))
    metrics = evaluate_model(loaded, X_test, y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0
