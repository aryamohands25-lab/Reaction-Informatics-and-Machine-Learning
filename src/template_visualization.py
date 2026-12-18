
import os
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/processed"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

TEMPLATE_FILE = os.path.join(
    DATA_DIR, "reaction_templates.csv"
)

BOND_FILE = os.path.join(
    DATA_DIR, "reaction_bond_changes.csv"
)

SUMMARY_FILE = os.path.join(
    DATA_DIR, "template_extraction_summary.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING TEMPLATE DATA")
    print("=" * 55)

    templates = pd.read_csv(TEMPLATE_FILE)
    bonds = pd.read_csv(BOND_FILE)
    summary = pd.read_csv(SUMMARY_FILE)

    print("Templates loaded:", len(templates))
    print("Bond changes loaded:", len(bonds))

    return templates, bonds, summary


# ============================================================
# VISUALIZATION 1: TOP REACTION TEMPLATES
# ============================================================

def plot_top_templates(templates):

    print("\nCreating top template visualization...")

    successful = templates[
        templates["extraction_status"] == "SUCCESS"
    ]

    if successful.empty:
        print("No successful templates available.")
        return

    frequencies = (
        successful["template_signature"]
        .value_counts()
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(12, 7))

    frequencies.plot(
        kind="barh"
    )

    plt.title(
        "Top 10 Most Frequent Reaction Template Signatures"
    )

    plt.xlabel("Frequency")
    plt.ylabel("Reaction Template Signature")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "top_reaction_templates.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# VISUALIZATION 2: BOND CHANGE DISTRIBUTION
# ============================================================

def plot_bond_changes(bonds):

    print("Creating bond change visualization...")

    if bonds.empty:
        print("No bond changes available.")
        return

    counts = bonds["change_type"].value_counts()

    plt.figure(figsize=(9, 6))

    counts.plot(
        kind="bar"
    )

    plt.title("Distribution of Reaction Bond Changes")
    plt.xlabel("Bond Change Type")
    plt.ylabel("Number of Detected Bond Changes")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "bond_change_distribution.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# VISUALIZATION 3: EXTRACTION STATUS
# ============================================================

def plot_extraction_status(templates, summary):

    print("Creating extraction status visualization...")

    status_counts = (
        templates["extraction_status"]
        .value_counts()
    )

    labels = status_counts.index.tolist()
    values = status_counts.values.tolist()

    plt.figure(figsize=(8, 7))

    plt.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Reaction Template Extraction Status")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "template_extraction_status.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nExtraction summary:")
    print(summary.to_string(index=False))


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\nREACTION TEMPLATE VISUALIZATION")
    print("=" * 55)

    required_files = [
        TEMPLATE_FILE,
        BOND_FILE,
        SUMMARY_FILE
    ]

    for file in required_files:
        if not os.path.exists(file):
            print("ERROR: Missing file:", file)
            return

    templates, bonds, summary = load_data()

    plot_top_templates(templates)
    plot_bond_changes(bonds)
    plot_extraction_status(templates, summary)

    print("\n" + "=" * 55)
    print("ALL TEMPLATE VISUALIZATIONS CREATED!")
    print("=" * 55)

    print("\nGenerated images:")

    print("1. results/top_reaction_templates.png")
    print("2. results/bond_change_distribution.png")
    print("3. results/template_extraction_status.png")


if __name__ == "__main__":
    main()
