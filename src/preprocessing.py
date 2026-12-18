
import os
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split

# Suppress unnecessary RDKit warnings
RDLogger.DisableLog("rdApp.warning")

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

INPUT_FILE = "data/raw/USPTO_50K.csv"
OUTPUT_FOLDER = "data/processed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("\nUSPTO-50K REACTION PREPROCESSING")
print("=" * 50)

# ==========================================
# 2. LOAD ORIGINAL DATASET
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\nOriginal dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

required_columns = ["id", "class", "reactions"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# ==========================================
# 3. REMOVE MISSING AND EXACT DUPLICATES
# ==========================================

initial_count = len(df)

df = df.dropna(subset=required_columns)

# Remove only completely identical records.
# Different reactions from the same patent are retained.
df = df.drop_duplicates()

print("\nRecords before cleaning:", initial_count)
print("Records after basic cleaning:", len(df))

# ==========================================
# 4. SPLIT REACTION SMILES
# ==========================================

def parse_reaction(reaction):

    parts = str(reaction).strip().split(">")

    if len(parts) != 3:
        return None

    reactants, reagents, products = parts

    if not reactants.strip() or not products.strip():
        return None

    return {
        "reactants": reactants.strip(),
        "reagents": reagents.strip(),
        "products": products.strip()
    }


# ==========================================
# 5. VALIDATE MOLECULES WITH RDKIT
# ==========================================

def validate_smiles_side(smiles):

    molecules = smiles.split(".")

    if not molecules:
        return False

    for molecule_smiles in molecules:

        if not molecule_smiles.strip():
            return False

        molecule = Chem.MolFromSmiles(molecule_smiles)

        if molecule is None:
            return False

    return True


# ==========================================
# 6. PROCESS ALL REACTIONS
# ==========================================

processed_records = []
invalid_count = 0

for _, row in df.iterrows():

    reaction_data = parse_reaction(row["reactions"])

    if reaction_data is None:
        invalid_count += 1
        continue

    reactants = reaction_data["reactants"]
    products = reaction_data["products"]

    if not validate_smiles_side(reactants):
        invalid_count += 1
        continue

    if not validate_smiles_side(products):
        invalid_count += 1
        continue

    processed_records.append({
        "id": row["id"],
        "class": row["class"],
        "reactions": row["reactions"],
        "reactants": reactants,
        "reagents": reaction_data["reagents"],
        "products": products
    })


# ==========================================
# 7. CREATE CLEAN DATASET
# ==========================================

clean_df = pd.DataFrame(processed_records)

if clean_df.empty:
    raise ValueError("No valid reactions found.")

clean_file = os.path.join(
    OUTPUT_FOLDER,
    "USPTO_50K_cleaned.csv"
)

clean_df.to_csv(clean_file, index=False)

print("\nPREPROCESSING RESULTS")
print("-" * 50)

print("Valid reactions:", len(clean_df))
print("Invalid reactions:", invalid_count)

# ==========================================
# 8. CHECK REACTION CLASS DISTRIBUTION
# ==========================================

print("\nFULL DATASET CLASS DISTRIBUTION")
print("-" * 50)

print(clean_df["class"].value_counts().sort_index())

# ==========================================
# 9. SELECT STRATIFIED SAMPLE OF 1000
# ==========================================

if len(clean_df) < 1000:
    raise ValueError(
        "Fewer than 1000 valid reactions available."
    )

class_counts = clean_df["class"].value_counts()

# Stratified sampling requires at least 2 records
# per class and enough records for the test split.
if class_counts.min() < 2:
    raise ValueError(
        "A reaction class has fewer than 2 records. "
        "Review class distribution before sampling."
    )

sample_df, _ = train_test_split(
    clean_df,
    train_size=1000,
    stratify=clean_df["class"],
    random_state=42
)

sample_df = sample_df.reset_index(drop=True)

sample_file = os.path.join(
    OUTPUT_FOLDER,
    "USPTO_1000_sample.csv"
)

sample_df.to_csv(sample_file, index=False)

# ==========================================
# 10. DISPLAY SAMPLE CLASS DISTRIBUTION
# ==========================================

print("\n1000-REACTION SAMPLE CLASS DISTRIBUTION")
print("-" * 50)

print(sample_df["class"].value_counts().sort_index())

print("\nFinal sample shape:", sample_df.shape)

# ==========================================
# 11. SAVE SUMMARY
# ==========================================

summary = pd.DataFrame({
    "metric": [
        "Original records",
        "Records after basic cleaning",
        "Valid reactions",
        "Invalid reactions",
        "Selected sample size",
        "Number of reaction classes"
    ],
    "value": [
        initial_count,
        len(df),
        len(clean_df),
        invalid_count,
        len(sample_df),
        clean_df["class"].nunique()
    ]
})

summary.to_csv(
    os.path.join(OUTPUT_FOLDER, "preprocessing_summary.csv"),
    index=False
)

# ==========================================
# 12. COMPLETION
# ==========================================

print("\nSAVED FILES")
print("-" * 50)

print(clean_file)
print(sample_file)
print("data/processed/preprocessing_summary.csv")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
