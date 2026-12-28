from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "dataset" / "Crop_recommendation.csv"
RANDOM_STATE = 42


def load_data():
    """Read the dataset and split it into features (X) and target (y)."""
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns="label")
    y = df["label"]
    return X, y


def split_data(X, y):
    """Keep 20% aside for testing, with every crop equally represented."""
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def build_models():
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\n5-fold cross-validation accuracy (training data only):")
    for name, model in build_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=folds)
        print(f"{name:15s} mean = {scores.mean():.4f}   std = {scores.std():.4f}")


if __name__ == "__main__":
    main()