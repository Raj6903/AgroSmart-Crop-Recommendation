from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
IMAGE_DIR = BASE_DIR / "images"
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns="label"), df["label"]


def build_models():
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }


def save_confusion_matrix(name, y_test, predictions):
    fig, ax = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, ax=ax, cmap="Greens",
        xticks_rotation=90, colorbar=False,
    )
    ax.set_title(f"Confusion matrix: {name}")
    fig.tight_layout()
    file_name = name.lower().replace(" ", "_")
    fig.savefig(IMAGE_DIR / f"confusion_{file_name}.png", dpi=150)
    plt.close(fig)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    fitted_models = {}

    for name, model in build_models().items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=folds)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="macro", zero_division=0
        )
        results.append({
            "Model": name,
            "CV Accuracy": cv_scores.mean(),
            "Test Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
        })
        fitted_models[name] = model
        save_confusion_matrix(name, y_test, predictions)

    results_df = pd.DataFrame(results)
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv(MODEL_DIR / "model_results.csv", index=False)

    best_name = results_df.loc[results_df["CV Accuracy"].idxmax(), "Model"]
    best_model = fitted_models[best_name]
    print(f"\nSelected model: {best_name}\n")
    print(classification_report(y_test, best_model.predict(X_test), zero_division=0))

    # Save the model with extra details that the app will need
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": list(X.columns),
        "ranges": {col: (X_train[col].min(), X_train[col].max()) for col in X.columns},
    }
    joblib.dump(bundle, MODEL_DIR / "crop_model.pkl", compress=3)
    print("Model saved to models/crop_model.pkl")


if __name__ == "__main__":
    main()