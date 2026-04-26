import json
import os

import joblib
import pandas as pd
import yaml
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")

def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    n_estimators = params["train"]["n_estimators"]
    random_state = params["train"]["random_state"]

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    X_train = train.drop("target", axis=1)
    y_train = train["target"]

    X_test = test.drop("target", axis=1)
    y_test = test["target"]

    with mlflow.start_run():

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"Accuracy: {acc}")

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/model.pkl")

        # MLflow логирование
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_metric("accuracy", acc)

        mlflow.log_artifact("models/model.pkl")


if __name__ == "__main__":
    main()