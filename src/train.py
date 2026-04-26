import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import json


def main():
    # читаем данные
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    # делим на X / y
    X_train = train.drop("target", axis=1)
    y_train = train["target"]

    X_test = test.drop("target", axis=1)
    y_test = test["target"]

    # модель
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # предсказания
    preds = model.predict(X_test)

    # метрика
    acc = accuracy_score(y_test, preds)

    print(f"Accuracy: {acc}")

    # сохраняем модель
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    # сохраняем метрики
    metrics = {"accuracy": acc}
    with open("metrics.json", "w") as f:
        json.dump(metrics, f)


if __name__ == "__main__":
    main()