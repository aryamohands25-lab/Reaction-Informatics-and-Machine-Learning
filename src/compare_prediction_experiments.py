
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load both experiment results
full = pd.read_csv(
    "data/processed/reaction_model_comparison.csv"
)

reactant = pd.read_csv(
    "data/processed/reactant_only_model_comparison.csv"
)

# Normalize column names
full = full.rename(columns={
    "model": "Model",
    "accuracy": "Accuracy",
    "precision_macro": "Macro Precision",
    "recall_macro": "Macro Recall",
    "f1_macro": "Macro F1"
})

reactant = reactant.rename(columns={
    "Model": "Model",
    "Accuracy": "Accuracy",
    "Macro Precision": "Macro Precision",
    "Macro Recall": "Macro Recall",
    "Macro F1": "Macro F1"
})

metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

# Add experiment names
full["Experiment"] = "Reactants + Products"
reactant["Experiment"] = "Reactants Only"

# Combine results
combined = pd.concat(
    [full, reactant],
    ignore_index=True
)

combined = combined[
    ["Experiment", "Model"] + metrics
]

# Save comparison table
combined.to_csv(
    "data/processed/prediction_experiment_comparison.csv",
    index=False
)

print("\nUNIFIED MODEL COMPARISON")
print("=" * 65)
print(combined.to_string(index=False))

# Create grouped metric charts
for metric in metrics:

    pivot = combined.pivot(
        index="Model",
        columns="Experiment",
        values=metric
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5)
    )

    ax.set_title(f"{metric}: Full Reaction vs Reactant-only")
    ax.set_ylabel(metric)
    ax.set_xlabel("Machine Learning Model")
    ax.set_ylim(0, 1)
    ax.legend(title="Experiment")
    
    plt.xticks(rotation=15)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_")

    plt.savefig(
        f"results/comparison_{filename}.png",
        dpi=300
    )

    plt.close()

# Create a written summary
summary = """
REACTION CLASSIFICATION EXPERIMENT COMPARISON

Dataset:
USPTO-50K stratified sample of 1,000 reactions.

Training and testing:
800 training reactions and 200 testing reactions.
Random state: 42.

Experiment 1: Full reaction fingerprints
Features: Reactant and product Morgan fingerprints.
Fingerprint dimensions: 4096.
This is a retrospective classification experiment.

Experiment 2: Reactant-only fingerprints
Features: Reactant Morgan fingerprints only.
Fingerprint dimensions: 2048.
This is a more realistic prospective reaction-class
classification setup because product information is not used.

Important findings:
- Full reaction fingerprints contain information from products.
- Reactant-only classification is a more realistic prediction task.
- Model performance varies depending on the evaluation metric.
- The dataset is imbalanced across reaction classes.
- Rare classes have very few test examples.

Limitations:
- Only 1,000 reactions were used for these experiments.
- Results use a single stratified train/test split.
- Minority-class performance is unreliable.
- These models classify reaction classes; they do not predict
  reaction products, yields, or optimal reaction conditions.
- Further validation and larger datasets are required.
"""

with open(
    "results/prediction_experiment_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\nComparison charts generated.")
print("Comparison CSV saved.")
print("Experiment summary saved.")

print("\nGenerated files:")
print("1. prediction_experiment_comparison.csv")
print("2. comparison_accuracy.png")
print("3. comparison_macro_precision.png")
print("4. comparison_macro_recall.png")
print("5. comparison_macro_f1.png")
print("6. prediction_experiment_summary.txt")
