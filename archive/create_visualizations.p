
import os
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Create results folder
os.makedirs("results", exist_ok=True)

# Load reaction dataset
reactions = pd.read_csv("data/sample_reactions.csv")

# Generate molecular fingerprints
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048
)

fingerprints = []

for smiles in reactions["reactant_smiles"]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    fingerprint = generator.GetFingerprint(molecule)
    array = [0] * 2048
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    fingerprints.append(array)

# 1. Reaction clustering visualization
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(fingerprints)

pca = PCA(n_components=2)
reduced = pca.fit_transform(fingerprints)

plt.figure(figsize=(8, 6))
plt.scatter(
    reduced[:, 0],
    reduced[:, 1],
    c=clusters,
    s=70
)
plt.title("Reaction Clustering using K-Means")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.tight_layout()
plt.savefig("results/reaction_clustering.png", dpi=300)
plt.close()

# 2. Model accuracy comparison
models = [
    "Template-label model",
    "Reactant-fingerprint model"
]
accuracies = [1.000, 0.667]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.ylim(0, 1.1)
plt.ylabel("Accuracy")
plt.title("Comparison of Reaction Classification Models")
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=300)
plt.close()

# 3. Sonogashira condition ranking
conditions = pd.read_csv("ranked_condition_candidates.csv")
conditions = conditions.sort_values(
    "predicted_yield", ascending=False
).head(10)

labels = (
    conditions["catalyst"].astype(str)
    + " | "
    + conditions["solvent"].astype(str)
    + " | "
    + conditions["temperature_C"].astype(str)
    + " C"
)

plt.figure(figsize=(11, 7))
plt.barh(labels[::-1], conditions["predicted_yield"][::-1])
plt.xlabel("Illustrative predicted yield")
plt.title("Top 10 Sonogashira Reaction Conditions")
plt.tight_layout()
plt.savefig("results/condition_ranking.png", dpi=300)
plt.close()

print("All three graphs created successfully!")
print("Open the results folder to view them.")
