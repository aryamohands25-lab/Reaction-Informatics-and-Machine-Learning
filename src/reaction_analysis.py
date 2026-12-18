
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/processed/USPTO_1000_sample.csv"
OUTPUT_DIR = "data/processed"
RESULTS_DIR = "results"

FINGERPRINT_SIZE = 2048
FINGERPRINT_RADIUS = 2
NUMBER_OF_CLUSTERS = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("\nREACTION INFORMATICS ANALYSIS")
print("=" * 55)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading processed USPTO-50K sample...")

df = pd.read_csv(INPUT_FILE)

print("Number of reactions:", len(df))
print("Available columns:", df.columns.tolist())


# --------------------------------------------------
# 3. INITIALIZE RDKit FINGERPRINT GENERATOR
# --------------------------------------------------

fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=FINGERPRINT_RADIUS,
    fpSize=FINGERPRINT_SIZE
)


# --------------------------------------------------
# 4. GENERATE MOLECULAR FINGERPRINTS
# --------------------------------------------------

def generate_side_fingerprint(smiles_text):

    combined = np.zeros(FINGERPRINT_SIZE, dtype=np.int8)

    if not isinstance(smiles_text, str) or not smiles_text.strip():
        return combined

    molecules = smiles_text.split(".")

    for molecule_smiles in molecules:

        molecule_smiles = molecule_smiles.strip()

        if not molecule_smiles:
            continue

        molecule = Chem.MolFromSmiles(molecule_smiles)

        if molecule is None:
            continue

        fingerprint = fingerprint_generator.GetFingerprint(molecule)

        array = np.zeros(FINGERPRINT_SIZE, dtype=np.int8)

        DataStructs.ConvertToNumpyArray(fingerprint, array)

        combined = np.maximum(combined, array)

    return combined


def generate_reaction_fingerprint(reaction_smiles):

    parts = str(reaction_smiles).split(">")

    if len(parts) != 3:
        return None

    reactants = parts[0]
    products = parts[2]

    reactant_fp = generate_side_fingerprint(reactants)
    product_fp = generate_side_fingerprint(products)

    # Combine reactant and product fingerprints.
    reaction_fp = np.concatenate([
        reactant_fp,
        product_fp
    ])

    return reaction_fp


print("\nGenerating reaction fingerprints...")

fingerprints = []
valid_rows = []

for index, row in df.iterrows():

    reaction_fp = generate_reaction_fingerprint(
        row["reactions"]
    )

    if reaction_fp is not None:
        fingerprints.append(reaction_fp)
        valid_rows.append(index)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1} reactions")


X = np.array(fingerprints, dtype=np.int8)

analysis_df = df.loc[valid_rows].copy().reset_index(drop=True)

print("\nFingerprint generation completed.")
print("Valid reaction fingerprints:", len(X))
print("Fingerprint matrix shape:", X.shape)


# --------------------------------------------------
# 5. SAVE FINGERPRINTS
# --------------------------------------------------

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "reaction_fingerprints.npz"),
    fingerprints=X
)

print("\nSaved reaction fingerprints.")


# --------------------------------------------------
# 6. REACTION CLUSTERING
# --------------------------------------------------

print("\nPerforming K-Means reaction clustering...")

if len(X) <= NUMBER_OF_CLUSTERS:
    raise ValueError("Not enough reactions for the requested number of clusters.")

model = KMeans(
    n_clusters=NUMBER_OF_CLUSTERS,
    random_state=42,
    n_init=10
)

cluster_labels = model.fit_predict(X)

analysis_df["cluster"] = cluster_labels

print("\nReaction clustering completed.")

print("\nCLUSTER DISTRIBUTION")
print("-" * 45)

print(
    analysis_df["cluster"]
    .value_counts()
    .sort_index()
)


# --------------------------------------------------
# 7. SAVE CLUSTERED DATA
# --------------------------------------------------

cluster_file = os.path.join(
    OUTPUT_DIR,
    "USPTO_reaction_clusters.csv"
)

analysis_df.to_csv(cluster_file, index=False)

print("\nSaved clustered reaction dataset.")


# --------------------------------------------------
# 8. CLUSTER SUMMARY
# --------------------------------------------------

cluster_summary = (
    analysis_df.groupby("cluster")
    .agg(
        reaction_count=("reactions", "count"),
        most_common_reaction_class=(
            "class",
            lambda values: values.mode().iloc[0]
        )
    )
    .reset_index()
)

cluster_summary.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_summary.csv"),
    index=False
)

print("\nCLUSTER SUMMARY")
print(cluster_summary.to_string(index=False))


# --------------------------------------------------
# 9. REACTION CLASS VS CLUSTER
# --------------------------------------------------

class_cluster_table = pd.crosstab(
    analysis_df["class"],
    analysis_df["cluster"]
)

class_cluster_table.to_csv(
    os.path.join(OUTPUT_DIR, "class_cluster_distribution.csv")
)


# --------------------------------------------------
# 10. SILHOUETTE SCORE
# --------------------------------------------------

print("\nCalculating clustering quality...")

if len(np.unique(cluster_labels)) > 1 and len(X) > NUMBER_OF_CLUSTERS:

    score = silhouette_score(
        X,
        cluster_labels,
        sample_size=min(500, len(X)),
        random_state=42
    )

else:
    score = None

if score is not None:
    print("Silhouette score:", round(score, 4))


# --------------------------------------------------
# 11. PCA DIMENSIONALITY REDUCTION
# --------------------------------------------------

print("\nReducing fingerprint dimensions using PCA...")

pca = PCA(
    n_components=2,
    random_state=42
)

reduced_features = pca.fit_transform(X)

pca_df = pd.DataFrame({
    "PCA_1": reduced_features[:, 0],
    "PCA_2": reduced_features[:, 1],
    "cluster": cluster_labels,
    "reaction_class": analysis_df["class"]
})

pca_df.to_csv(
    os.path.join(OUTPUT_DIR, "reaction_pca_coordinates.csv"),
    index=False
)


# --------------------------------------------------
# 12. VISUALIZATION 1: REACTION CLUSTERS
# --------------------------------------------------

print("\nCreating reaction cluster visualization...")

plt.figure(figsize=(10, 7))

for cluster in sorted(np.unique(cluster_labels)):

    mask = cluster_labels == cluster

    plt.scatter(
        reduced_features[mask, 0],
        reduced_features[mask, 1],
        label=f"Cluster {cluster}",
        alpha=0.7,
        s=35
    )

plt.title("USPTO-50K Reaction Fingerprint Clusters")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "reaction_clusters.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. VISUALIZATION 2: CLUSTER SIZES
# --------------------------------------------------

print("Creating cluster distribution visualization...")

cluster_counts = (
    analysis_df["cluster"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(9, 5))

plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

plt.title("Number of Reactions in Each Cluster")
plt.xlabel("Reaction Cluster")
plt.ylabel("Number of Reactions")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "cluster_distribution.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. VISUALIZATION 3: REACTION CLASS DISTRIBUTION
# --------------------------------------------------

print("Creating reaction class distribution visualization...")

class_counts = (
    analysis_df["class"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(9, 5))

plt.bar(
    class_counts.index.astype(str),
    class_counts.values
)

plt.title("USPTO-50K Reaction Class Distribution")
plt.xlabel("Reaction Class")
plt.ylabel("Number of Reactions")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "reaction_class_distribution.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 15. SAVE ANALYSIS SUMMARY
# --------------------------------------------------

summary = {
    "total_input_reactions": len(df),
    "valid_fingerprints": len(X),
    "fingerprint_size_per_side": FINGERPRINT_SIZE,
    "combined_fingerprint_size": X.shape[1],
    "number_of_clusters": NUMBER_OF_CLUSTERS,
    "silhouette_score": score
}

pd.DataFrame([summary]).to_csv(
    os.path.join(OUTPUT_DIR, "reaction_analysis_summary.csv"),
    index=False
)


# --------------------------------------------------
# 16. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("REACTION ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nGenerated processed files:")
print("1. reaction_fingerprints.npz")
print("2. USPTO_reaction_clusters.csv")
print("3. cluster_summary.csv")
print("4. class_cluster_distribution.csv")
print("5. reaction_pca_coordinates.csv")
print("6. reaction_analysis_summary.csv")

print("\nGenerated visualizations:")
print("1. reaction_clusters.png")
print("2. cluster_distribution.png")
print("3. reaction_class_distribution.png")

print("\nAll analysis files are saved.")
