import os

import pandas as pd
from sklearn.datasets import load_iris


def main():
    os.makedirs("data/raw", exist_ok=True)

    iris = load_iris(as_frame=True)
    df = iris.frame

    output_path = "data/raw/data.csv"
    df.to_csv(output_path, index=False)

    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()