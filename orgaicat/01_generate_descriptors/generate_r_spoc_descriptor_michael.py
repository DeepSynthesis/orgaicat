#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate a combined and optimized descriptor set for chemical reactions.

This script creates a unified descriptor block for each reaction component (molecule), which is concatenated from the following three parts:
1. ECFP (Morgan Fingerprints): Captures detailed local structural features.
2. MACCS Keys: Identifies key functional groups.
3. RDKit 2D Descriptors: Provides physicochemical properties.

The final reaction fingerprint is concatenated from the following parts:
- Unified descriptor block of the catalyst.
- Unified descriptor block of the solvent/additive.
- Reaction transformation difference vector (product descriptor block - (reactant1 + reactant2) descriptor block).
- Reaction temperature.
"""

import os
import logging
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
import warnings

# Suppress non-critical warnings from RDKit
from rdkit import rdBase
rdBase.DisableLog('rdApp.warning')
warnings.filterwarnings("ignore")

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# --- Helper Functions ---
def smiles_to_mol(smiles):
    if not isinstance(smiles, str) or not smiles.strip(): return None
    try:
        return Chem.MolFromSmiles(smiles.strip())
    except Exception: return None

# --- Core Descriptor Generation Functions ---
def generate_molecular_descriptor_block(smiles, component_name, fp_gen, nBits, rdkit_descs):
    """
    Generate a unified, combined molecular descriptor block for a single reaction component (which may contain multiple molecules).
    - For fingerprints (ECFP, MACCS), mixtures are handled by summing.
    - For physicochemical properties (RDKit 2D), mixtures are handled by averaging.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        logger.warning(f"Empty SMILES provided for {component_name}")
        return None

    mols = [smiles_to_mol(s) for s in smiles.split('.')]
    mols = [m for m in mols if m is not None]

    if not mols:
        logger.warning(f"Unable to create any molecules from SMILES: {component_name} - {smiles}")
        return None

    # --- 1. Fingerprints (ECFP, MACCS) - Sum ---
    total_ecfp = np.zeros(nBits, dtype=int)
    total_maccs = np.zeros(167, dtype=int) # MACCS keys are fixed at 167 bits
    for mol in mols:
        total_ecfp += np.array(fp_gen.GetFingerprint(mol))
        total_maccs += np.array(MACCSkeys.GenMACCSKeys(mol))
    
    # --- 2. Physicochemical Properties (RDKit 2D) - Average ---
    all_rdkit_descs = []
    for mol in mols:
        vals = [f(mol) for f in rdkit_descs]
        # Replace possible NaN/Inf values in calculations with 0
        all_rdkit_descs.append(np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0))
    
    avg_rdkit = np.mean(all_rdkit_descs, axis=0)
    
    # --- 3. Concatenate all descriptors to form the final molecular descriptor block ---
    return np.concatenate([total_ecfp, total_maccs, avg_rdkit])


# --- Main Processing Flow ---
def process_reaction_data(data_path, output_path, radius=2, nBits=1024):
    logger.info(f"Reading data from {data_path}...")
    df = pd.read_excel(data_path)
    logger.info(f"Successfully loaded {len(df)} reactions")

    # --- Initialize descriptor generators and lists ---
    fp_generator = GetMorganGenerator(radius=radius, fpSize=nBits, includeChirality=True)
    rdkit_desc_calculators = [func for name, func in Descriptors.descList]
    rdkit_desc_names = [name for name, func in Descriptors.descList]
    logger.info(f"Initialized descriptor generators: ECFP(nBits={nBits}), MACCS(167), RDKit 2D({len(rdkit_desc_calculators)})")

    final_reaction_vectors = []
    valid_indices = []

    for idx, row in df.iterrows():
        if idx % 100 == 0: logger.info(f"Processing reaction {idx}/{len(df)}")

        try:
            # Generate unified molecular descriptor blocks for each component
            cat_desc = generate_molecular_descriptor_block(row['cat_1_canonical_smiles'], "catalyst", fp_generator, nBits, rdkit_desc_calculators)
            r1_desc = generate_molecular_descriptor_block(row['reactant_1_canonical_smiles'], "reactant 1", fp_generator, nBits, rdkit_desc_calculators)
            r2_desc = generate_molecular_descriptor_block(row['reactant_2_canonical_smiles'], "reactant 2", fp_generator, nBits, rdkit_desc_calculators)
            prod_desc = generate_molecular_descriptor_block(row['product_1_canonical_smiles'], "product", fp_generator, nBits, rdkit_desc_calculators)
            solv_add_desc = generate_molecular_descriptor_block(row['s12_a12_smiles'], "solvent/additive", fp_generator, nBits, rdkit_desc_calculators)

            # Skip this reaction if descriptor generation fails for any component
            if any(d is None for d in [cat_desc, r1_desc, r2_desc, prod_desc, solv_add_desc]):
                logger.warning(f"Skipping reaction {idx} due to missing descriptors")
                continue

            # --- Build the final reaction fingerprint ---
            # 1. Calculate the difference vector of descriptor blocks
            diff_desc = prod_desc - (r1_desc + r2_desc)
            
            # 2. Concatenate [catalyst, solvent/additive, difference vector, temperature]
            final_vector = np.concatenate([
                cat_desc,
                solv_add_desc,
                diff_desc,
                [row['temperature']] # Add temperature as the last feature
            ])
            
            final_reaction_vectors.append(final_vector)
            valid_indices.append(idx)

        except Exception as e:
            logger.error(f"Serious error occurred while processing reaction {idx}: {e}", exc_info=True)
            continue

    if not final_reaction_vectors:
        logger.error("Failed to generate any valid combined descriptors.")
        return

    # --- Create feature names for DataFrame ---
    molecular_block_names = [f'ecfp_{i}' for i in range(nBits)] + \
                            [f'maccs_{i}' for i in range(167)] + \
                            [f'rdkit_{name}' for name in rdkit_desc_names]

    cat_feature_names = [f'cat_{name}' for name in molecular_block_names]
    solv_feature_names = [f'solv_{name}' for name in molecular_block_names]
    diff_feature_names = [f'diff_{name}' for name in molecular_block_names]
    
    all_feature_names = cat_feature_names + solv_feature_names + diff_feature_names + ['temperature']

    # --- Create and save final DataFrame ---
    result_df = pd.DataFrame(final_reaction_vectors, columns=all_feature_names)
    result_df['p1_ee'] = df.loc[valid_indices, 'p1_ee'].values
    
    logger.info(f"Saving {len(all_feature_names)} features for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info("Script completed successfully.")


def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','michael_addition.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'michael_r_spoc_descriptors.csv')

    process_reaction_data(input_file, output_file, radius=2, nBits=1024)

if __name__ == "__main__":
    main()