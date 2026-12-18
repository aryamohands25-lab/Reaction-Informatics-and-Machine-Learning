
import os
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel


warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("\nSONOGASHIRA BAYESIAN OPTIMIZATION")
print("=" * 55)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

data = pd.read_csv("data/sonogashira_conditions.csv")

required_columns = [
    "catalyst",
    "base",
    "solvent",
    "temperature_C",
    "yield_percent"
]

if not all(column in data.columns for column in required_columns):
    raise ValueError("The CSV does not contain all required columns.")

data = data[required_columns].dropna()

print("\nDataset loaded:", len(data), "records")
print("\nObserved illustrative yield statistics:")
print(data["yield_percent"].describe())

# --------------------------------------------------
# 2. PREPARE FEATURES
# --------------------------------------------------

categorical_features = ["catalyst", "base", "solvent"]
numeric_features = ["temperature_C"]

X = data[categorical_features + numeric_features]
y = data["yield_percent"].to_numpy()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    ]
)

X_transformed = preprocessor.fit_transform(X)

# --------------------------------------------------
# 3. TRAIN GAUSSIAN PROCESS MODEL
# --------------------------------------------------

print("\nTraining Gaussian Process model...")

kernel = (
    ConstantKernel(1.0, (0.1, 10.0))
    * Matern(length_scale=1.0, nu=2.5)
    + WhiteKernel(noise_level=1.0)
)

gp = GaussianProcessRegressor(
    kernel=kernel,
    alpha=1e-5,
    normalize_y=True,
    n_restarts_optimizer=3,
    random_state=42
)

gp.fit(X_transformed, y)

print("Gaussian Process model trained.")
print("Learned kernel:")
print(gp.kernel_)

# --------------------------------------------------
# 4. CREATE CANDIDATE CONDITIONS
# --------------------------------------------------

print("\nGenerating candidate conditions...")

catalysts = sorted(data["catalyst"].unique())
bases = sorted(data["base"].unique())
solvents = sorted(data["solvent"].unique())

temperatures = list(range(50, 121, 5))

candidate_rows = list(
    itertools.product(
        catalysts,
        bases,
        solvents,
        temperatures
    )
)

candidates = pd.DataFrame(
    candidate_rows,
    columns=[
        "catalyst",
        "base",
        "solvent",
        "temperature_C"
    ]
)

print("Candidate conditions generated:", len(candidates))

# --------------------------------------------------
# 5. PREDICT CANDIDATE PERFORMANCE
# --------------------------------------------------

candidate_transformed = preprocessor.transform(candidates)

predicted_yield, predicted_std = gp.predict(
    candidate_transformed,
    return_std=True
)

# Expected Improvement
best_observed = np.max(y)

improvement = predicted_yield - best_observed

z = np.zeros_like(improvement)

valid = predicted_std > 1e-9

z[valid] = improvement[valid] / predicted_std[valid]

expected_improvement = np.zeros_like(improvement)

expected_improvement[valid] = (
    improvement[valid] * norm.cdf(z[valid])
    + predicted_std[valid] * norm.pdf(z[valid])
)

# --------------------------------------------------
# 6. RANK CANDIDATE CONDITIONS
# --------------------------------------------------

candidates["predicted_yield_percent"] = predicted_yield
candidates["prediction_uncertainty"] = predicted_std
candidates["expected_improvement"] = expected_improvement

ranked = candidates.sort_values(
    by="expected_improvement",
    ascending=False
).reset_index(drop=True)

ranked.insert(
    0,
    "rank",
    range(1, len(ranked) + 1)
)

ranked.to_csv(
    "data/processed/sonogashira_bayesian_candidates.csv",
    index=False
)

print("\nTOP 10 CANDIDATE CONDITIONS")
print("=" * 75)

print(
    ranked.head(10).to_string(index=False)
)

# --------------------------------------------------
# 7. SAVE MODEL SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([{
    "dataset_records": len(data),
    "candidate_conditions": len(candidates),
    "best_observed_illustrative_yield": best_observed,
    "highest_predicted_yield": candidates[
        "predicted_yield_percent"
    ].max(),
    "highest_expected_improvement": candidates[
        "expected_improvement"
    ].max()
}])

summary.to_csv(
    "data/processed/sonogashira_optimization_summary.csv",
    index=False
)

# --------------------------------------------------
# 8. VISUALIZE TOP CANDIDATES
# --------------------------------------------------

top = ranked.head(10).copy()

labels = (
    top["catalyst"].astype(str)
    + " | "
    + top["base"].astype(str)
    + " | "
    + top["solvent"].astype(str)
    + " | "
    + top["temperature_C"].astype(str)
    + " C"
)

plt.figure(figsize=(12, 7))

plt.barh(
    labels[::-1],
    top["predicted_yield_percent"][::-1]
)

plt.xlabel("Predicted illustrative yield (%)")
plt.ylabel("Candidate reaction conditions")
plt.title("Top 10 Sonogashira Candidate Conditions")

plt.tight_layout()

plt.savefig(
    "results/sonogashira_bayesian_ranking.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. UNCERTAINTY VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    candidates["predicted_yield_percent"],
    candidates["prediction_uncertainty"],
    alpha=0.65
)

plt.xlabel("Predicted illustrative yield (%)")
plt.ylabel("Prediction uncertainty")
plt.title("Bayesian Optimization: Prediction vs Uncertainty")

plt.tight_layout()

plt.savefig(
    "results/sonogashira_prediction_uncertainty.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. FINISH
# --------------------------------------------------

print("\n" + "=" * 55)
print("SONOGASHIRA OPTIMIZATION COMPLETED")
print("=" * 55)

print("\nGenerated files:")
print("1. sonogashira_bayesian_candidates.csv")
print("2. sonogashira_optimization_summary.csv")
print("3. sonogashira_bayesian_ranking.png")
print("4. sonogashira_prediction_uncertainty.png")

print(
    "\nNOTE: These are model-generated rankings based on "
    "12 illustrative records."
)

print(
    "No new laboratory experiments or measured yields "
    "were generated."
)
