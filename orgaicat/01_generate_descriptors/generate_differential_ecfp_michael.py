#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate ECFP (Extended-Connectivity Fingerprints) descriptors for chemical reactions.
This version uses the modern MorganGenerator API from RDKit and the correct method calls.

The reaction descriptor is constructed by concatenating three components:
1. ECFP of the catalyst.
2. ECFP of the solvents and additives.
3. A difference fingerprint between products and reactants (product - (reactant_1 + reactant_2)),
   which captures the structural transformation of the reaction.
"""

import os
import logging
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def smiles_to_mol(smiles):
    """
    Convert SMILES string to RDKit mol object.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        return mol
    except Exception as e:
        logger.warning(f"Error converting SMILES to molecule: {smiles} - {str(e)}")
        return None

def generate_ecfp_for_component(smiles, component_name, fp_generator, nBits):
    """
    Generate ECFP (Morgan Fingerprint) for a reaction component using a pre-configured generator.
    
    Args:
        smiles (str): SMILES string
        component_name (str): Name of the component (for logging)
        fp_generator: An initialized RDKit fingerprint generator instance.
        nBits (int): Length of the fingerprint bit vector (for array initialization).
    
    Returns:
        numpy.ndarray: ECFP descriptor or None if generation fails
    """
    if not isinstance(smiles, str) or not smiles.strip():
        logger.warning(f"Empty or invalid SMILES for {component_name}")
        return None
    
    try:
        if '.' in smiles:
            mol_list = [smiles_to_mol(s) for s in smiles.split('.')]
            total_fp = np.zeros(nBits, dtype=int)
            valid_mols = 0
            for mol in mol_list:
                if mol is not None:
                    fp = fp_generator.GetFingerprint(mol)
                    total_fp += np.array(fp)
                    valid_mols += 1
            if valid_mols > 0:
                return total_fp
            else:
                logger.warning(f"Failed to generate ECFP for any molecule in {component_name}: {smiles}")
                return None
        else:
            mol = smiles_to_mol(smiles)
            if mol:
                fp = fp_generator.GetFingerprint(mol)
                return np.array(fp)
            else:
                logger.warning(f"Failed to convert SMILES to molecule for {component_name}: {smiles}")
                return None
    except Exception as e:
        logger.warning(f"Error generating ECFP for {component_name} ({smiles}): {str(e)}")
        return None

def process_reaction_data(data_path, output_path, radius=2, nBits=1024):
    """
    Process reaction data and generate ECFP-based descriptors.
    """
    logger.info(f"Reading data from {data_path}")
    try:
        df = pd.read_excel(data_path)
        logger.info(f"Successfully loaded data with {len(df)} reactions")
    except Exception as e:
        logger.error(f"Error reading Excel file: {str(e)}")
        return
    
    required_columns = [
        'cat_1_canonical_smiles', 'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles',
        'product_1_canonical_smiles', 's12_a12_smiles', 'temperature', 'p1_ee'
    ]
    
    if not all(col in df.columns for col in required_columns):
        missing_cols = [col for col in required_columns if col not in df.columns]
        logger.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    fp_generator = GetMorganGenerator(radius=radius, fpSize=nBits, includeChirality=True)
    logger.info(f"Initialized MorganGenerator with radius={radius} and fpSize={nBits}")
    
    reaction_descriptors = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            logger.info(f"Processing reaction {idx}/{len(df)}")
        
        try:
            cat_fp = generate_ecfp_for_component(row['cat_1_canonical_smiles'], "catalyst", fp_generator, nBits)
            react1_fp = generate_ecfp_for_component(row['reactant_1_canonical_smiles'], "reactant 1", fp_generator, nBits)
            react2_fp = generate_ecfp_for_component(row['reactant_2_canonical_smiles'], "reactant 2", fp_generator, nBits)
            prod_fp = generate_ecfp_for_component(row['product_1_canonical_smiles'], "product", fp_generator, nBits)
            solv_add_fp = generate_ecfp_for_component(row['s12_a12_smiles'], "solvent/additive", fp_generator, nBits)
            
            if any(fp is None for fp in [cat_fp, react1_fp, react2_fp, prod_fp, solv_add_fp]):
                logger.warning(f"Skipping reaction {idx} due to missing descriptors")
                continue
            
            diff_fp = prod_fp - (react1_fp + react2_fp)
            reaction_fp = np.concatenate([cat_fp, solv_add_fp, diff_fp])
            
            reaction_descriptors.append(reaction_fp)
            valid_indices.append(idx)
            
        except Exception as e:
            logger.warning(f"Error processing reaction {idx}: {str(e)}")
            continue
    
    if not reaction_descriptors:
        logger.error("No valid ECFP descriptors were generated")
        return
    
    cat_feature_names = [f'cat_fp_{i}' for i in range(nBits)]
    solv_feature_names = [f'solv_fp_{i}' for i in range(nBits)]
    diff_feature_names = [f'diff_fp_{i}' for i in range(nBits)]
    feature_names = cat_feature_names + solv_feature_names + diff_feature_names
    
    result_df = pd.DataFrame(reaction_descriptors, columns=feature_names)
    
    result_df['temperature'] = df.loc[valid_indices, 'temperature'].values
    result_df['p1_ee'] = df.loc[valid_indices, 'p1_ee'].values
    
    for col in required_columns[:-2]: 
        result_df[col] = df.loc[valid_indices, col].values
    
    logger.info(f"Saving descriptors for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved descriptors to {output_path}")
    
    logger.info(f"Generated descriptors shape: {result_df.shape}")
    logger.info(f"Number of features: {len(feature_names) + 1}")
    logger.info(f"Number of valid reactions: {len(result_df)}")
    logger.info(f"Number of skipped reactions: {len(df) - len(result_df)}")

def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','michael_addition.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'michael_differential_ecfp_descriptors.csv')
    
    process_reaction_data(input_file, output_file, radius=2, nBits=1024)

if __name__ == "__main__":
    main()