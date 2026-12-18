"""
Simple Reaction Informatics demo.
Run: python reaction_informatics.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def fingerprint(smiles, n_bits=1024):
    """Return a Morgan fingerprint for one SMILES string."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def run_reaction_demo():
    print("\\n=== 1. Reaction grouping and simple prediction ===")
    reactions = pd.read_csv(DATA / "sample_reactions.csv")
    X = np.vstack([fingerprint(s) for s in reactions["reactant_smiles"]])

    # Unsupervised grouping of reactants into broad similarity clusters.
    n_clusters = min(4, len(reactions))
    clusters = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X)
    reactions["cluster"] = clusters
    print(f"Loaded {len(reactions)} illustrative reactions.")
    print("Cluster counts:")
    print(reactions["cluster"].value_counts().sort_index().to_string())

    # Compare a simple template-label feature against reactant fingerprints.
    # The label is supplied in the toy file; it is not automatically extracted.
    y = reactions["template_label"]
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.30, random_state=42
    )

    template_features = pd.get_dummies(reactions[["template_label"]])
    template_model = RandomForestClassifier(n_estimators=100, random_state=42)
    template_model.fit(template_features.iloc[idx_train], y.iloc[idx_train])
    template_pred = template_model.predict(template_features.iloc[idx_test])

    fp_model = RandomForestClassifier(n_estimators=200, random_state=42)
    fp_model.fit(X[idx_train], y.iloc[idx_train])
    fp_pred = fp_model.predict(X[idx_test])

    print("\\nHoldout accuracy (small toy dataset; interpret cautiously):")
    print(f"Template-label feature model: {accuracy_score(y.iloc[idx_test], template_pred):.3f}")
    print(f"Reactant-fingerprint model:   {accuracy_score(y.iloc[idx_test], fp_pred):.3f}")
    print("\\nClustered reaction preview:")
    print(reactions[["reactant_smiles","product_smiles","template_label","cluster"]].head(8).to_string(index=False))

def run_condition_demo():
    print("\\n=== 2. Sonogashira condition ranking (Bayesian-optimization demo) ===")
    data = pd.read_csv(DATA / "sonogashira_conditions.csv")
    categorical = ["catalyst", "base", "solvent"]
    numeric = ["temperature_C"]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])
    X = preprocessor.fit_transform(data[categorical + numeric])
    y = data["yield_percent"].to_numpy()

    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42)
    gp.fit(X, y)

    # Small candidate grid: rank combinations, not claim a validated optimum.
    candidates = []
    catalysts = sorted(data["catalyst"].unique())
    bases = sorted(data["base"].unique())
    solvents = sorted(data["solvent"].unique())
    for catalyst in catalysts:
        for base in bases:
            for solvent in solvents:
                for temp in [60, 70, 80, 90, 100]:
                    candidates.append((catalyst, base, solvent, temp))
    cand = pd.DataFrame(candidates, columns=categorical + numeric)
    Xc = preprocessor.transform(cand)
    mean, std = gp.predict(Xc, return_std=True)

    # Upper-confidence-bound score: predicted yield + exploration bonus.
    exploration_weight = 0.5
    cand["predicted_yield"] = mean
    cand["uncertainty"] = std
    cand["ranking_score"] = mean + exploration_weight * std
    best = cand.sort_values("ranking_score", ascending=False).head(10)

    print("Top 10 candidate conditions (illustrative model ranking):")
    print(best[["catalyst","base","solvent","temperature_C",
                "predicted_yield","uncertainty","ranking_score"]]
          .round(1).to_string(index=False))
    best.to_csv(ROOT / "ranked_condition_candidates.csv", index=False)
    print("\\nSaved full ranking to ranked_condition_candidates.csv")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    run_reaction_demo()
    run_condition_demo()
    print("\\nDone. See README.md for scope and limitations.")

