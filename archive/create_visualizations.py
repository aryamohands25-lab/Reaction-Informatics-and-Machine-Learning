
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================================
# 1. CREATE RESULTS FOLDER
# ==========================================

os.makedirs("results", exist_ok=True)

print("\nStarting reaction informatics visualizations...")

# ==========================================
# 2. LOAD REACTION DATASET
# ==========================================

reactions = pd.read_csv("data/sample_reactions.csv")

print("Loaded", len(reactions), "reactions.")

# ==========================================
# 3. GENERATE MOLECULAR FINGERPRINTS
# ==========================================

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)

fingerprints = []

for smiles in reactions["reactant_smiles"]:

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    fingerprint = generator.GetFingerprint(molecule)

    # Convert RDKit fingerprint into NumPy array
    array = np.zeros(2048, dtype=np.int8)

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        array
    )

    fingerprints.append(array)

fingerprints = np.array(fingerprints)

print("Molecular fingerprints generated.")

# ==========================================
# 4. GRAPH 1: REACTION CLUSTERING
# ==========================================

print("\nCreating reaction clustering graph...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(fingerprints)

pca = PCA(n_components=2)

reduced = pca.fit_transform(fingerprints)

plt.figure(figsize=(9, 6))

plt.scatter(
    reduced[:, 0],
    reduced[:, 1],
    c=clusters,
    s=90,
    edgecolors="black"
)

plt.title("Reaction Clustering using K-Means")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.colorbar(label="Cluster")

plt.tight_layout()

plt.savefig(
    "results/reaction_clustering.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. GRAPH 2: MODEL ACCURACY COMPARISON
# ==========================================

print("Creating model comparison graph...")

models = [
    "Template-label model",
    "Reactant-fingerprint model"
]

accuracies = [
    1.000,
    0.667
]

plt.figure(figsize=(8, 5))

plt.bar(
    models,
    accuracies
)

plt.ylim(0, 1.1)

plt.ylabel("Accuracy")

plt.title("Reaction Classification Model Comparison")

plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. GRAPH 3: SONOGASHIRA CONDITION RANKING
# ==========================================

print("Creating Sonogashira condition ranking graph...")

conditions = pd.read_csv(
    "ranked_condition_candidates.csv"
)

conditions = conditions.sort_values(
    by="predicted_yield",
    ascending=True
).tail(10)

labels = (
    conditions["catalyst"].astype(str)
    + " | "
    + conditions["solvent"].astype(str)
    + " | "
    + conditions["temperature_C"].astype(str)
    + " C"
)

plt.figure(figsize=(11, 7))

plt.barh(
    labels,
    conditions["predicted_yield"]
)

plt.xlabel("Illustrative predicted yield")

plt.ylabel("Reaction conditions")

plt.title("Top 10 Sonogashira Reaction Conditions")

plt.tight_layout()

plt.savefig(
    "results/condition_ranking.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. FINISHED
# ==========================================

print("\n===================================")
print("ALL VISUALIZATIONS CREATED!")
print("===================================")

print("\nGenerated files:")

print("1. reaction_clustering.png")
print("2. model_comparison.png")
print("3. condition_ranking.png")

print("\nCheck the results folder.")
