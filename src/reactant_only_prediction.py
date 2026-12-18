
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Create output folders
os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("\nStarting reactant-only reaction classification...\n")

# Load dataset
data = pd.read_csv("data/processed/USPTO_1000_sample.csv")

print("Dataset loaded:", len(data), "reactions")

# Generate Morgan fingerprints using reactants only
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)

fingerprints = []
labels = []
valid_indices = []

for index, row in data.iterrows():

    reaction = str(row["reactions"])

    # Remove escaped parentheses
    reaction = reaction.replace(r"\(", "(").replace(r"\)", ")")

    parts = reaction.split(">")

    if len(parts) != 3:
        continue

    reactants = parts[0]

    # Parse reactant molecules
    mol = Chem.MolFromSmiles(reactants)

    if mol is None:
        continue

    # Generate fingerprint from reactants only
    fp = generator.GetFingerprint(mol)

    arr = np.zeros((2048,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)

    fingerprints.append(arr)
    labels.append(row["class"])
    valid_indices.append(index)

X = np.array(fingerprints)
y = np.array(labels)

print("Valid reactions:", len(X))
print("Fingerprint shape:", X.shape)
print("Number of reaction classes:", len(np.unique(y)))

if len(X) == 0:
    raise ValueError("No valid reactant fingerprints were generated.")

# Save fingerprints
np.savez_compressed(
    "data/processed/reactant_only_fingerprints.npz",
    fingerprints=X,
    labels=y,
    original_indices=np.array(valid_indices)
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining reactions:", len(X_train))
print("Testing reactions:", len(X_test))

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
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

results = []
prediction_records = []

# Train and evaluate
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save individual predictions
    for actual, predicted in zip(y_test, predictions):
        prediction_records.append({
            "Model": name,
            "Actual Class": actual,
            "Predicted Class": predicted,
            "Correct": actual == predicted
        })

    # Save confusion matrix
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        xticks_rotation="vertical",
        cmap="Blues"
    )

    display.ax_.set_title(
        f"Reactant-only Confusion Matrix: {name}"
    )

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"results/reactant_only_confusion_matrix_{filename}.png",
        dpi=300
    )
    plt.close()

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/processed/reactant_only_model_comparison.csv",
    index=False
)

pd.DataFrame(prediction_records).to_csv(
    "data/processed/reactant_only_predictions.csv",
    index=False
)

# Plot model comparison
plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Model")
plt.title("Reactant-only Model Accuracy Comparison")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "results/reactant_only_model_comparison.png",
    dpi=300
)

plt.close()

print("\n========================================")
print("REACTANT-ONLY CLASSIFICATION COMPLETED")
print("========================================")

print(results_df.to_string(index=False))

print("\nGenerated files:")
print("1. reactant_only_fingerprints.npz")
print("2. reactant_only_model_comparison.csv")
print("3. reactant_only_predictions.csv")
print("4. reactant_only_model_comparison.png")
print("5. Three confusion matrix images")

print("\nAll results saved successfully.")
