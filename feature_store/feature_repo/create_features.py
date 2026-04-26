import os
from datetime import datetime

import pandas as pd
from sklearn.datasets import load_iris


def main():
    os.makedirs("data", exist_ok=True)

    iris = load_iris(as_frame=True)
    df = iris.frame.reset_index().rename(columns={
        "index": "iris_id",
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })

    df["event_timestamp"] = pd.Timestamp(datetime.utcnow())
    df = df[[
        "iris_id",
        "event_timestamp",
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]]

    df.to_parquet("data/iris_features.parquet", index=False)

    print("Saved data/iris_features.parquet")
    print(df.head())


if __name__ == "__main__":
    main()