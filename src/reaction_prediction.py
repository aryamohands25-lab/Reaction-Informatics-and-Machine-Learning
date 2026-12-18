
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/processed"
RESULTS_DIR = "results"

FINGERPRINT_FILE = os.path.join(
    DATA_DIR, "reaction_fingerprints.npz"
)

DATASET_FILE = os.path.join(
    DATA_DIR, "USPTO_1000_sample.csv"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING REACTION DATA")
    print("=" * 60)

    if not os.path.exists(FINGERPRINT_FILE):
        raise FileNotFoundError(FINGERPRINT_FILE)

    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(DATASET_FILE)

    fingerprint_data = np.load(FINGERPRINT_FILE)

    print("Fingerprint file arrays:", fingerprint_data.files)

    if "fingerprints" not in fingerprint_data.files:
        raise ValueError(
            "Expected 'fingerprints' array was not found. "
            "Check the keys printed above."
        )

    X = fingerprint_data["fingerprints"]

    df = pd.read_csv(DATASET_FILE)

    if "class" not in df.columns:
        raise ValueError("Reaction class column not found.")

    y = df["class"].to_numpy()

    if len(X) != len(y):
        raise ValueError(
            f"Fingerprint rows ({len(X)}) do not match "
            f"reaction labels ({len(y)})."
        )

    print("Fingerprint shape:", X.shape)
    print("Reaction labels:", len(y))
    print("Number of reaction classes:", len(np.unique(y)))

    return X, y


# ============================================================
# TRAIN AND TEST SPLIT
# ============================================================

def split_data(X, y):

    print("\nSPLITTING DATA")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# DEFINE MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(
                class_weight="balanced",
                random_state=42,
                max_iter=5000
            ))
        ])
    }

    return models


# ============================================================
# MODEL TRAINING AND EVALUATION
# ============================================================

def train_and_evaluate(models, X_train, X_test, y_train, y_test):

    print("\nTRAINING AND EVALUATING MODELS")
    print("=" * 60)

    results = []
    predictions = {}

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        results.append({
            "model": name,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1
        })

        predictions[name] = y_pred

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                y_pred,
                zero_division=0
            )
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False
    )

    results_df.to_csv(
        os.path.join(
            DATA_DIR,
            "reaction_model_comparison.csv"
        ),
        index=False
    )

    return results_df, predictions


# ============================================================
# VISUALIZATION 1: MODEL COMPARISON
# ============================================================

def plot_model_comparison(results_df):

    print("\nCreating model comparison graph...")

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    plot_df = results_df.set_index("model")[metrics]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_title("Reaction Classification Model Comparison")
    ax.set_xlabel("Machine Learning Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=15)
    plt.legend(title="Evaluation Metrics")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "reaction_model_comparison.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# VISUALIZATION 2: CONFUSION MATRICES
# ============================================================

def plot_confusion_matrices(
    predictions,
    y_test
):

    print("Creating confusion matrices...")

    for name, y_pred in predictions.items():

        fig, ax = plt.subplots(figsize=(9, 8))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            ax=ax,
            cmap="Blues",
            xticks_rotation="vertical",
            colorbar=False
        )

        ax.set_title(f"Confusion Matrix - {name}")

        plt.tight_layout()

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        plt.savefig(
            os.path.join(
                RESULTS_DIR,
                f"confusion_matrix_{safe_name}.png"
            ),
            dpi=300
        )

        plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(predictions, y_test):

    prediction_df = pd.DataFrame({
        "actual_class": y_test
    })

    for name, y_pred in predictions.items():

        column_name = (
            name.lower()
            .replace(" ", "_")
            + "_prediction"
        )

        prediction_df[column_name] = y_pred

    prediction_df.to_csv(
        os.path.join(
            DATA_DIR,
            "reaction_predictions.csv"
        ),
        index=False
    )

    print("Predictions saved.")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\nREACTION CLASSIFICATION PROJECT")
    print("=" * 60)

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    models = create_models()

    results_df, predictions = train_and_evaluate(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    plot_model_comparison(results_df)

    plot_confusion_matrices(
        predictions,
        y_test
    )

    save_predictions(
        predictions,
        y_test
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBEST MODEL:")
    print(results_df.iloc[0]["model"])

    print("\n" + "=" * 60)
    print("REACTION PREDICTION COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("1. data/processed/reaction_model_comparison.csv")
    print("2. data/processed/reaction_predictions.csv")
    print("3. results/reaction_model_comparison.png")
    print("4. results/confusion_matrix_logistic_regression.png")
    print("5. results/confusion_matrix_random_forest.png")
    print("6. results/confusion_matrix_linear_svm.png")


if __name__ == "__main__":
    main()
