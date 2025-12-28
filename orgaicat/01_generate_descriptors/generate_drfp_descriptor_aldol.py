#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate DRFP descriptors for chemical reactions.

This script processes a dataset of chemical reactions, constructs reaction SMILES,
and then generates DRFP (Differential Reaction Fingerprints) for each reaction.

The reaction SMILES are constructed in the format:
'reactant_1.reactant_2.catalyst.solvent_additive>>product'
"""

import os
import logging
import pandas as pd
import numpy as np
from drfp import DrfpEncoder

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_reaction_data(data_path, output_path):
    """
    Process reaction data to generate and save DRFP descriptors.

    Args:
        data_path (str): Path to the Excel file with reaction data.
        output_path (str): Path to save the output CSV file with descriptors.
    """
    logger.info(f"Reading data from {data_path}")
    try:
        df = pd.read_excel(data_path)
        logger.info(f"Successfully loaded data with {len(df)} reactions")
    except Exception as e:
        logger.error(f"Error reading Excel file: {str(e)}")
        return

    # Check if all required columns are present
    required_columns = [
        'cat_1_canonical_smiles', 
        'reactant_1_canonical_smiles',
        'reactant_2_canonical_smiles',
        'product_1_canonical_smiles', 
        's12_a12_smiles',
        'temperature',
        'p1_ee'
    ]
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    # Create empty lists to store reaction SMILES and corresponding valid indices
    reaction_smiles_list = []
    valid_indices = []

    logger.info("Constructing reaction SMILES...")
    # Process each reaction to build the reaction SMILES string
    for idx, row in df.iterrows():
        if idx > 0 and idx % 200 == 0:
            logger.info(f"Processing reaction {idx}/{len(df)}")
        
        try:
            # Get SMILES for all components
            r1_smiles = row['reactant_1_canonical_smiles']
            r2_smiles = row['reactant_2_canonical_smiles']
            cat_smiles = row['cat_1_canonical_smiles']
            prod_smiles = row['product_1_canonical_smiles']
            solv_add_smiles = row['s12_a12_smiles']

            # Ensure essential SMILES are valid strings
            essential_smiles = [r1_smiles, r2_smiles, cat_smiles, prod_smiles]
            if any(not isinstance(s, str) or not s.strip() for s in essential_smiles):
                logger.warning(f"Skipping reaction {idx} due to missing essential SMILES.")
                continue

            # Build the precursor (left side of '>>')
            precursors = [r1_smiles, r2_smiles, cat_smiles]
            # Add solvent/additive if it exists
            if isinstance(solv_add_smiles, str) and solv_add_smiles.strip():
                precursors.append(solv_add_smiles)
            
            reactant_side = '.'.join(precursors)
            
            # Construct the full reaction SMILES
            reaction_smiles = f"{reactant_side}>>{prod_smiles}"
            
            reaction_smiles_list.append(reaction_smiles)
            valid_indices.append(idx)

        except Exception as e:
            logger.warning(f"Error processing row {idx}: {str(e)}")
            continue
    
    if not reaction_smiles_list:
        logger.error("No valid reaction SMILES were constructed. Aborting.")
        return
        
    logger.info(f"Successfully constructed {len(reaction_smiles_list)} reaction SMILES.")
    logger.info("Generating DRFP descriptors for all reactions...")

    # Generate DRFP descriptors in a batch
    # This is much more efficient than one by one
    try:
        drfp_descriptors = DrfpEncoder.encode(reaction_smiles_list, n_folded_length=2048)
        drfp_array = np.array(drfp_descriptors, dtype=np.float32)
    except Exception as e:
        logger.error(f"DRFP encoding failed: {str(e)}")
        return

    logger.info("DRFP generation complete.")

    # Create feature names for the DRFP descriptor
    n_drfp_features = drfp_array.shape[1]
    feature_names = [f'drfp_{i}' for i in range(n_drfp_features)]
    
    # Create the result dataframe from the DRFP numpy array
    result_df = pd.DataFrame(drfp_array, columns=feature_names)
    
    # Add temperature feature
    # Note: .values is important to align data correctly with the new dataframe index
    temperatures = df.loc[valid_indices, 'temperature'].values
    result_df['temperature'] = temperatures
    
    # Add target variable (ee value)
    result_df['p1_ee'] = df.loc[valid_indices, 'p1_ee'].values
    
    # Add key SMILES columns to preserve reaction information
    for col in ['cat_1_canonical_smiles', 'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles', 
                'product_1_canonical_smiles', 's12_a12_smiles']:
        result_df[col] = df.loc[valid_indices, col].values
    
    # Save the final dataframe to CSV
    logger.info(f"Saving descriptors for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved descriptors to {output_path}")
    
    # Print basic statistics
    logger.info(f"Generated descriptors shape: {drfp_array.shape}")
    logger.info(f"Number of features: {drfp_array.shape[1]} (DRFP) + 1 (Temperature)")
    logger.info(f"Number of valid reactions: {len(result_df)}")
    logger.info(f"Number of skipped reactions: {len(df) - len(result_df)}")

def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','aldol_reaction.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'aldol_drfp_descriptors.csv')
    
    process_reaction_data(input_file, output_file)

if __name__ == "__main__":
    main()