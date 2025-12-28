#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate ECFP descriptors for chemical reactions using the recommended MorganGenerator.
(Version 4 - Corrected for specific RDKit API version)

This script processes a dataset of chemical reactions and generates ECFP
(Extended-Connectivity Fingerprints) for the catalyst, reactants, product,
and solvent/additives. It handles multi-component SMILES (e.g., for solvents)
by summing their fingerprints. These component fingerprints are then concatenated
to form the final descriptor for each reaction.
"""

import os
import logging
import pandas as pd
import numpy as np
from rdkit import Chem
# CORRECTED IMPORT: Use GetMorganGenerator as suggested by the ImportError
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def generate_ecfp(smiles, fp_generator, n_bits):
    """
    Generate ECFP (Morgan Fingerprint) for a given SMILES string using a pre-configured generator.
    Handles single and multi-component SMILES (separated by '.').

    Args:
        smiles (str): The SMILES string of the molecule(s).
        fp_generator: An initialized RDKit fingerprint generator instance.
        n_bits (int): The length of the fingerprint bit vector (for array initialization).

    Returns:
        numpy.ndarray: The ECFP fingerprint as a numpy array. Returns a zero
                       vector if the SMILES is invalid or cannot be parsed.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return np.zeros(n_bits, dtype=np.int32)
    
    try:
        # Handle multi-component SMILES (e.g., solvent mixtures)
        if '.' in smiles:
            mol_list = [Chem.MolFromSmiles(s) for s in smiles.split('.')]
            total_fp = np.zeros(n_bits, dtype=np.int32)
            valid_mols = 0
            for mol in mol_list:
                if mol is not None:
                    fp = fp_generator.GetFingerprint(mol)
                    total_fp += np.array(fp, dtype=np.int32)
                    valid_mols += 1
            if valid_mols > 0:
                return total_fp
            else:
                logger.warning(f"Could not parse any molecule in mixture: {smiles}")
                return np.zeros(n_bits, dtype=np.int32)
        
        # Handle single-component SMILES
        else:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logger.warning(f"Could not parse SMILES: {smiles}")
                return np.zeros(n_bits, dtype=np.int32)
            
            fp = fp_generator.GetFingerprint(mol)
            return np.array(fp, dtype=np.int32)

    except Exception as e:
        logger.error(f"Error generating ECFP for SMILES '{smiles}': {e}")
        return np.zeros(n_bits, dtype=np.int32)

def process_reaction_data(data_path, output_path, n_bits=2048, radius=2):
    """
    Process reaction data to generate and save concatenated ECFP descriptors.

    Args:
        data_path (str): Path to the Excel file with reaction data.
        output_path (str): Path to save the output CSV file with descriptors.
        n_bits (int): The length of the ECFP fingerprint for each component.
        radius (int): The radius for the Morgan fingerprint (ECFP).
    """
    logger.info(f"Reading data from {data_path}")
    try:
        df = pd.read_excel(data_path)
        logger.info(f"Successfully loaded data with {len(df)} reactions")
    except Exception as e:
        logger.error(f"Error reading Excel file: {str(e)}")
        return

    columns_to_encode = [
        'cat_1_canonical_smiles', 
        'reactant_1_canonical_smiles',
        'reactant_2_canonical_smiles',
        'product_1_canonical_smiles',
        's12_a12_smiles'
    ]
    
    required_columns = columns_to_encode + ['temperature', 'p1_ee']
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    # CORRECTED INITIALIZATION: Use the imported GetMorganGenerator function
    logger.info(f"Initializing MorganGenerator with radius={radius} and fpSize={n_bits}")
    fp_generator = GetMorganGenerator(radius=radius, fpSize=n_bits)

    logger.info("Generating and concatenating ECFP descriptors for each reaction...")
    
    all_descriptors = []
    for index, row in df.iterrows():
        if index > 0 and index % 200 == 0:
            logger.info(f"Processing reaction {index}/{len(df)}")
            
        component_fps = [generate_ecfp(row[col], fp_generator, n_bits) for col in columns_to_encode]
        reaction_descriptor = np.concatenate(component_fps)
        all_descriptors.append(reaction_descriptor)
        
    descriptor_array = np.array(all_descriptors)
    
    prefixes = ['cat', 'r1', 'r2', 'prod', 'solv_add']
    feature_names = []
    for i, prefix in enumerate(prefixes):
        feature_names.extend([f'{prefix}_ecfp_{j}' for j in range(n_bits)])
        
    result_df = pd.DataFrame(descriptor_array, columns=feature_names)

    logger.info(f"Generated descriptor matrix with shape: {result_df.shape}")
    
    result_df['temperature'] = df['temperature']
    result_df['p1_ee'] = df['p1_ee']
    
    for col in columns_to_encode:
        result_df[col] = df[col]
        
    logger.info(f"Saving descriptors for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved descriptors to {output_path}")

def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','aldol_reaction.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'aldol_ecfp_descriptors.csv')

    process_reaction_data(input_file, output_file, n_bits=2048, radius=2)

if __name__ == "__main__":
    main()