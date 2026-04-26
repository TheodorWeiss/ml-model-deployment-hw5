import os
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import yaml


def main():
    # создаём папки
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # загружаем данные
    iris = load_iris(as_frame=True)
    df = iris.frame

    # сохраняем raw
    df.to_csv("data/raw/data.csv", index=False)

    # читаем параметры
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    test_size = params["prepare"]["test_size"]
    random_state = params["prepare"]["random_state"]

    # split
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"]
    )

    # сохраняем processed
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")


if __name__ == "__main__":
    main()