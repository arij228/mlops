import argparse
from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="MLOps Workshop 2 - Modular ML Pipeline")
    parser.add_argument(
        "--step",
        type=str,
        choices=["prepare", "train", "evaluate", "all"],
        default="all",
        help="Pipeline step to execute (prepare, train, evaluate, or all).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Churn_Modelling.csv",
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.joblib",
        help="File path to save or load the trained model.",
    )
    args = parser.parse_args()

    if args.step == "prepare":
        X_train, X_test, y_train, y_test = prepare_data(filepath=args.data)
        print(f"Data prepared: X_train={X_train.shape}, X_test={X_test.shape}")

    elif args.step == "train":
        X_train, _, y_train, _ = prepare_data(filepath=args.data)
        model = train_model(X_train, y_train)
        save_model(model, filepath=args.model_path)

    elif args.step == "evaluate":
        _, X_test, _, y_test = prepare_data(filepath=args.data)
        model = load_model(filepath=args.model_path)
        evaluate_model(model, X_test, y_test)

    elif args.step == "all":
        X_train, X_test, y_train, y_test = prepare_data(filepath=args.data)
        model = train_model(X_train, y_train)
        save_model(model, filepath=args.model_path)
        loaded_model = load_model(filepath=args.model_path)
        evaluate_model(loaded_model, X_test, y_test)


if __name__ == "__main__":
    main()
