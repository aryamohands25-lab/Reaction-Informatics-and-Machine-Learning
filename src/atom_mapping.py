
import os
import time
import pandas as pd

from rxnmapper import RXNMapper


# ============================================
# 1. CONFIGURATION
# ============================================

INPUT_FILE = "data/processed/USPTO_1000_sample.csv"
OUTPUT_DIR = "data/processed"

# Start with 100 reactions to verify the mapping.
# After successful testing, increase this to 1000.
REACTION_LIMIT = 100

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nATOM MAPPING AND REACTION PREPARATION")
print("=" * 55)


# ============================================
# 2. LOAD DATASET
# ============================================

print("\nLoading USPTO-50K sample...")

df = pd.read_csv(INPUT_FILE)

print("Total available reactions:", len(df))

if "reactions" not in df.columns:
    raise ValueError("The dataset does not contain a reactions column.")

df = df.head(REACTION_LIMIT).copy()

print("Reactions selected for mapping:", len(df))


# ============================================
# 3. INITIALIZE RXNMAPPER
# ============================================

print("\nLoading RXNMapper model...")
print("The first run may take some time.")

mapper = RXNMapper()

print("RXNMapper initialized successfully.")


# ============================================
# 4. PREPARE REACTION STRINGS
# ============================================

results = []

reaction_list = []

for index, row in df.iterrows():

    reaction = str(row["reactions"]).strip()

    parts = reaction.split(">")

    if len(parts) != 3:
        results.append({
            "original_index": index,
            "id": row.get("id", ""),
            "class": row.get("class", ""),
            "original_reaction": reaction,
            "mapped_reaction": "",
            "mapping_confidence": None,
            "status": "Invalid reaction format"
        })
        continue

    reaction_list.append({
        "index": index,
        "id": row.get("id", ""),
        "class": row.get("class", ""),
        "reaction": reaction
    })


# ============================================
# 5. PERFORM ATOM MAPPING
# ============================================

print("\nStarting atom mapping...")

for start in range(0, len(reaction_list), 10):

    batch = reaction_list[start:start + 10]

    batch_smiles = [
        item["reaction"] for item in batch
    ]

    try:

        mapped_results = mapper.get_attention_guided_atom_maps(
            batch_smiles
        )

        for item, mapped in zip(batch, mapped_results):

            mapped_reaction = mapped.get("mapped_rxn", "")
            confidence = mapped.get("confidence", None)

            status = (
                "Success"
                if mapped_reaction
                else "Mapping failed"
            )

            results.append({
                "original_index": item["index"],
                "id": item["id"],
                "class": item["class"],
                "original_reaction": item["reaction"],
                "mapped_reaction": mapped_reaction,
                "mapping_confidence": confidence,
                "status": status
            })

    except Exception as error:

        print(
            f"Batch starting at reaction {start + 1} failed: {error}"
        )

        # Retry individually if a batch fails.
        for item in batch:

            try:

                mapped = mapper.get_attention_guided_atom_maps(
                    [item["reaction"]]
                )[0]

                mapped_reaction = mapped.get("mapped_rxn", "")
                confidence = mapped.get("confidence", None)

                status = (
                    "Success"
                    if mapped_reaction
                    else "Mapping failed"
                )

            except Exception as individual_error:

                mapped_reaction = ""
                confidence = None
                status = f"Error: {individual_error}"

            results.append({
                "original_index": item["index"],
                "id": item["id"],
                "class": item["class"],
                "original_reaction": item["reaction"],
                "mapped_reaction": mapped_reaction,
                "mapping_confidence": confidence,
                "status": status
            })

    completed = min(start + len(batch), len(reaction_list))

    print(
        f"Processed {completed}/{len(reaction_list)} reactions"
    )


# ============================================
# 6. SAVE MAPPED REACTIONS
# ============================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "original_index"
).reset_index(drop=True)

output_file = os.path.join(
    OUTPUT_DIR,
    "USPTO_atom_mapped.csv"
)

results_df.to_csv(output_file, index=False)


# ============================================
# 7. ANALYSE MAPPING RESULTS
# ============================================

successful = results_df[
    results_df["status"] == "Success"
]

failed = len(results_df) - len(successful)

print("\n" + "=" * 55)
print("ATOM MAPPING RESULTS")
print("=" * 55)

print("Total selected reactions:", len(results_df))
print("Successfully mapped:", len(successful))
print("Failed mappings:", failed)

if len(successful) > 0:

    confidence_values = pd.to_numeric(
        successful["mapping_confidence"],
        errors="coerce"
    ).dropna()

    if len(confidence_values) > 0:

        print(
            "Average mapping confidence:",
            round(confidence_values.mean(), 4)
        )

        print(
            "Minimum mapping confidence:",
            round(confidence_values.min(), 4)
        )

        print(
            "Maximum mapping confidence:",
            round(confidence_values.max(), 4)
        )


# ============================================
# 8. SAVE SUMMARY
# ============================================

summary = pd.DataFrame([{
    "total_reactions": len(results_df),
    "successfully_mapped": len(successful),
    "failed": failed,
    "success_percentage": (
        round(len(successful) / len(results_df) * 100, 2)
        if len(results_df) else 0
    )
}])

summary.to_csv(
    os.path.join(OUTPUT_DIR, "atom_mapping_summary.csv"),
    index=False
)


# ============================================
# 9. DISPLAY EXAMPLES
# ============================================

print("\nMAPPED REACTION EXAMPLES")
print("-" * 55)

for _, row in successful.head(3).iterrows():

    print("\nOriginal:")
    print(row["original_reaction"])

    print("\nAtom mapped:")
    print(row["mapped_reaction"])

    print("\nConfidence:", row["mapping_confidence"])


# ============================================
# 10. COMPLETION
# ============================================

print("\n" + "=" * 55)
print("ATOM MAPPING STAGE COMPLETED")
print("=" * 55)

print("\nSaved files:")
print("1. data/processed/USPTO_atom_mapped.csv")
print("2. data/processed/atom_mapping_summary.csv")
