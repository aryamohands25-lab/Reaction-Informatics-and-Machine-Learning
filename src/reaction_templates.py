
import os
import pandas as pd
from rdkit import Chem

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/USPTO_atom_mapped.csv"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def clean_reaction_smiles(reaction):
    reaction = str(reaction).strip()
    reaction = reaction.replace(r"\(", "(")
    reaction = reaction.replace(r"\)", ")")
    return reaction


def parse_reaction(reaction):
    reaction = clean_reaction_smiles(reaction)
    parts = reaction.split(">")

    if len(parts) != 3:
        raise ValueError("Reaction must contain reactants>reagents>products")

    reactants = Chem.MolFromSmiles(parts[0])
    products = Chem.MolFromSmiles(parts[2])

    if reactants is None:
        raise ValueError("Could not parse reactant SMILES")

    if products is None:
        raise ValueError("Could not parse product SMILES")

    return reactants, products


def get_atom_map_dictionary(molecule):
    result = {}

    for atom in molecule.GetAtoms():
        map_number = atom.GetAtomMapNum()

        if map_number != 0:
            if map_number in result:
                raise ValueError(f"Duplicate atom-map number: {map_number}")

            result[map_number] = atom.GetIdx()

    return result


def get_bond_dictionary(molecule):
    result = {}

    for bond in molecule.GetBonds():
        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()

        map1 = atom1.GetAtomMapNum()
        map2 = atom2.GetAtomMapNum()

        if map1 == 0 or map2 == 0:
            continue

        key = tuple(sorted((map1, map2)))
        result[key] = str(bond.GetBondType())

    return result


def identify_bond_changes(reactants, products):
    reactant_bonds = get_bond_dictionary(reactants)
    product_bonds = get_bond_dictionary(products)

    changes = []

    all_bonds = set(reactant_bonds) | set(product_bonds)

    for bond in sorted(all_bonds):
        before = reactant_bonds.get(bond)
        after = product_bonds.get(bond)

        if before is None and after is not None:
            change_type = "FORMED"
        elif before is not None and after is None:
            change_type = "BROKEN"
        elif before != after:
            change_type = "ORDER_CHANGED"
        else:
            continue

        changes.append({
            "change_type": change_type,
            "atom_map_1": bond[0],
            "atom_map_2": bond[1],
            "bond_before": before or "",
            "bond_after": after or ""
        })

    return changes


def get_reaction_centre_atoms(changes):
    centre_atoms = set()

    for change in changes:
        centre_atoms.add(change["atom_map_1"])
        centre_atoms.add(change["atom_map_2"])

    return centre_atoms


def get_fragment_atoms(molecule, centre_atoms):
    atom_map_dict = get_atom_map_dictionary(molecule)
    selected_indices = set()

    for map_number in centre_atoms:
        if map_number not in atom_map_dict:
            continue

        atom_index = atom_map_dict[map_number]
        selected_indices.add(atom_index)

        atom = molecule.GetAtomWithIdx(atom_index)

        for neighbour in atom.GetNeighbors():
            selected_indices.add(neighbour.GetIdx())

    return sorted(selected_indices)


def fragment_to_smarts(molecule, atom_indices):
    """
    Generate SMARTS from selected atoms.

    Positional arguments are used for compatibility with
    different RDKit Python bindings.
    """
    if not atom_indices:
        return ""

    return Chem.MolFragmentToSmarts(
        molecule,
        atom_indices,
        [],
        True
    )


def make_fragment_smarts(molecule, centre_atoms, normalized_maps=None):
    atom_indices = get_fragment_atoms(molecule, centre_atoms)

    if not atom_indices:
        return ""

    mol_copy = Chem.Mol(molecule)

    if normalized_maps is not None:
        for atom in mol_copy.GetAtoms():
            original_map = atom.GetAtomMapNum()

            if original_map in normalized_maps:
                atom.SetAtomMapNum(normalized_maps[original_map])

    return fragment_to_smarts(mol_copy, atom_indices)


def make_unmapped_signature(molecule, centre_atoms):
    atom_indices = get_fragment_atoms(molecule, centre_atoms)

    if not atom_indices:
        return ""

    mol_copy = Chem.Mol(molecule)

    for atom in mol_copy.GetAtoms():
        atom.SetAtomMapNum(0)

    return fragment_to_smarts(mol_copy, atom_indices)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\nREACTION TEMPLATE EXTRACTION")
    print("=" * 60)

    if not os.path.exists(INPUT_FILE):
        print("ERROR: Input file not found:", INPUT_FILE)
        return

    print("Loading mapped reaction dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Dataset rows:", len(df))
    print("Available columns:", list(df.columns))

    reaction_column = find_column(
        df,
        [
            "mapped_reaction",
            "mapped_reaction_smiles",
            "atom_mapped_reaction",
            "mapped_rxn"
        ]
    )

    if reaction_column is None:
        print("ERROR: Mapped reaction column not found.")
        return

    print("Using reaction column:", reaction_column)

    df = df.dropna(subset=[reaction_column]).copy()
    df[reaction_column] = df[reaction_column].astype(str)

    df = df[
        df[reaction_column].str.contains(">", regex=False)
    ].copy()

    print("Reactions available:", len(df))

    template_records = []
    bond_change_records = []
    error_records = []

    successful_parses = 0
    reactions_with_changes = 0
    reactions_without_changes = 0

    # ========================================================
    # PROCESS REACTIONS
    # ========================================================

    for row_number, (_, row) in enumerate(df.iterrows(), start=1):

        reaction = row[reaction_column]

        try:
            reactants, products = parse_reaction(reaction)
            successful_parses += 1

            changes = identify_bond_changes(reactants, products)

            if not changes:
                reactions_without_changes += 1

                template_records.append({
                    "reaction_number": row_number,
                    "reaction_template": "",
                    "template_signature": "",
                    "bond_change_count": 0,
                    "extraction_status": "NO_BOND_CHANGES"
                })
                continue

            reactions_with_changes += 1

            for change in changes:
                record = {
                    "reaction_number": row_number,
                    "original_reaction": reaction
                }
                record.update(change)
                bond_change_records.append(record)

            centre_atoms = get_reaction_centre_atoms(changes)

            reactant_maps = get_atom_map_dictionary(reactants)
            product_maps = get_atom_map_dictionary(products)

            all_map_numbers = sorted(
                set(reactant_maps) | set(product_maps)
            )

            normalized_maps = {
                original: new_number
                for new_number, original in enumerate(
                    all_map_numbers, start=1
                )
            }

            reactant_smarts = make_fragment_smarts(
                reactants,
                centre_atoms,
                normalized_maps
            )

            product_smarts = make_fragment_smarts(
                products,
                centre_atoms,
                normalized_maps
            )

            reactant_signature = make_unmapped_signature(
                reactants, centre_atoms
            )

            product_signature = make_unmapped_signature(
                products, centre_atoms
            )

            if not reactant_smarts or not product_smarts:
                raise ValueError("Could not generate reaction SMARTS")

            reaction_template = (
                reactant_smarts + ">>" + product_smarts
            )

            template_signature = (
                reactant_signature + ">>" + product_signature
            )

            template_records.append({
                "reaction_number": row_number,
                "reaction_template": reaction_template,
                "template_signature": template_signature,
                "bond_change_count": len(changes),
                "extraction_status": "SUCCESS"
            })

        except Exception as error:

            error_records.append({
                "reaction_number": row_number,
                "error": str(error),
                "reaction": reaction
            })

            template_records.append({
                "reaction_number": row_number,
                "reaction_template": "",
                "template_signature": "",
                "bond_change_count": 0,
                "extraction_status": "ERROR"
            })

        if row_number % 10 == 0:
            print(f"Processed {row_number}/{len(df)} reactions")

    # ========================================================
    # CREATE DATAFRAMES
    # ========================================================

    templates_df = pd.DataFrame(template_records)
    changes_df = pd.DataFrame(bond_change_records)
    errors_df = pd.DataFrame(error_records)

    successful_templates = templates_df[
        templates_df["extraction_status"] == "SUCCESS"
    ]

    if not successful_templates.empty:
        frequency_df = (
            successful_templates["template_signature"]
            .value_counts()
            .rename_axis("template_signature")
            .reset_index(name="frequency")
        )
    else:
        frequency_df = pd.DataFrame(
            columns=["template_signature", "frequency"]
        )

    # ========================================================
    # SAVE OUTPUT FILES
    # ========================================================

    templates_df.to_csv(
        os.path.join(OUTPUT_DIR, "reaction_templates.csv"),
        index=False
    )

    changes_df.to_csv(
        os.path.join(OUTPUT_DIR, "reaction_bond_changes.csv"),
        index=False
    )

    frequency_df.to_csv(
        os.path.join(OUTPUT_DIR, "template_frequency.csv"),
        index=False
    )

    errors_df.to_csv(
        os.path.join(OUTPUT_DIR, "template_extraction_errors.csv"),
        index=False
    )

    extraction_count = len(successful_templates)
    total_count = len(df)

    extraction_percentage = (
        extraction_count / total_count * 100
        if total_count else 0
    )

    summary_df = pd.DataFrame([{
        "total_reactions": total_count,
        "successfully_parsed": successful_parses,
        "reactions_with_bond_changes": reactions_with_changes,
        "reactions_without_bond_changes": reactions_without_changes,
        "templates_extracted": extraction_count,
        "extraction_errors": len(error_records),
        "extraction_percentage": round(extraction_percentage, 2)
    }])

    summary_df.to_csv(
        os.path.join(OUTPUT_DIR, "template_extraction_summary.csv"),
        index=False
    )

    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("REACTION TEMPLATE EXTRACTION SUMMARY")
    print("=" * 60)

    print("Total reactions:", total_count)
    print("Successfully parsed:", successful_parses)
    print("Reactions with bond changes:", reactions_with_changes)
    print("Reactions without bond changes:", reactions_without_changes)
    print("Templates extracted:", extraction_count)
    print("Extraction errors:", len(error_records))
    print("Extraction percentage:", round(extraction_percentage, 2), "%")

    print("\nBOND CHANGE DISTRIBUTION")

    if not changes_df.empty:
        print(changes_df["change_type"].value_counts())
    else:
        print("No bond changes detected.")

    print("\nUNIQUE TEMPLATE SIGNATURES:", len(frequency_df))

    print("\nTOP 10 TEMPLATE SIGNATURES")

    if not frequency_df.empty:
        print(frequency_df.head(10).to_string(index=False))
    else:
        print("No template signatures generated.")

    if not errors_df.empty:
        print("\nFIRST 5 EXTRACTION ERRORS")
        print(
            errors_df.head(5)[
                ["reaction_number", "error"]
            ].to_string(index=False)
        )

    print("\n" + "=" * 60)
    print("TEMPLATE EXTRACTION COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("1. reaction_templates.csv")
    print("2. reaction_bond_changes.csv")
    print("3. template_frequency.csv")
    print("4. template_extraction_summary.csv")
    print("5. template_extraction_errors.csv")


if __name__ == "__main__":
    main()
