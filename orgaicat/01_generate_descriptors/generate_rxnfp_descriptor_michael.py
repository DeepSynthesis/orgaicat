#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate RXNFP descriptors for chemical reactions.
(Version 5 - Ultimate Fix: Hiding GPU from the environment)

This script processes a dataset of chemical reactions, constructs reaction SMILES,
and then generates RXNFP (reaction fingerprints) using a pre-trained
transformer model.
"""

# ULTIMATE FIX: Set the environment variable to hide the GPU from PyTorch.
# This MUST be done BEFORE importing torch or rxnfp.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import logging
import pandas as pd
import numpy as np

# Import the necessary components from the rxnfp library
from rxnfp.transformer_fingerprints import (
    RXNBERTFingerprintGenerator,
    get_default_model_and_tokenizer
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_reaction_data(data_path, output_path):
    """
    Process reaction data to generate and save RXNFP descriptors.

    Args:
        data_path (str): Path to the Excel file with reaction data.
        output_path (str): Path to save the output CSV file with descriptors.
    """
    # 1. Load the pre-trained model and tokenizer ONCE.
    logger.info("Loading RXNFP model and tokenizer... (This may take a moment)")
    try:
        model, tokenizer = get_default_model_and_tokenizer()
        # The environment variable should make the device='cpu' part redundant,
        # but we keep it for clarity. The model will not see any GPUs to use.
        model.to('cpu') 
        rxnfp_generator = RXNBERTFingerprintGenerator(model, tokenizer)

        logger.info("RXNFP model and tokenizer loaded successfully on CPU.")
    except Exception as e:
        logger.error(f"Failed to load RXNFP model. Please ensure 'rxnfp' is installed correctly. Error: {e}")
        return

    logger.info(f"Reading reaction data from {data_path}")
    try:
        df = pd.read_excel(data_path, engine='openpyxl')
        logger.info(f"Successfully loaded data with {len(df)} reactions")
    except Exception as e:
        logger.error(f"Error reading Excel file: {str(e)}")
        logger.error("Please ensure 'openpyxl' is installed in your environment (`pip install openpyxl`).")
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

    # 2. Construct reaction SMILES from the dataframe
    reaction_smiles_list = []
    valid_indices = []
    logger.info("Constructing reaction SMILES strings...")
    for idx, row in df.iterrows():
        try:
            r1_smiles = row['reactant_1_canonical_smiles']
            r2_smiles = row['reactant_2_canonical_smiles']
            cat_smiles = row['cat_1_canonical_smiles']
            prod_smiles = row['product_1_canonical_smiles']
            solv_add_smiles = row['s12_a12_smiles']

            if not all(isinstance(s, str) and s.strip() for s in [r1_smiles, r2_smiles, prod_smiles]):
                logger.warning(f"Skipping reaction {idx} due to missing essential SMILES.")
                continue

            precursors = [r1_smiles, r2_smiles]
            if isinstance(cat_smiles, str) and cat_smiles.strip():
                precursors.append(cat_smiles)
            if isinstance(solv_add_smiles, str) and solv_add_smiles.strip():
                precursors.append(solv_add_smiles)
            
            reactant_side = '.'.join(precursors)
            reaction_smiles = f"{reactant_side}>>{prod_smiles}"
            
            reaction_smiles_list.append(reaction_smiles)
            valid_indices.append(idx)
        except Exception as e:
            logger.warning(f"Error processing row {idx} to create reaction SMILES: {str(e)}")
            continue

    if not reaction_smiles_list:
        logger.error("No valid reaction SMILES were constructed. Aborting.")
        return
        
    logger.info(f"Successfully constructed {len(reaction_smiles_list)} reaction SMILES.")
    
    # 3. Generate fingerprints in a batch for efficiency
    logger.info("Generating RXNFP descriptors for all reactions (on CPU)...")
    try:
        rxn_fps = rxnfp_generator.convert_batch(reaction_smiles_list)
        descriptor_array = np.array(rxn_fps)
    except Exception as e:
        logger.error(f"RXNFP generation failed. Error: {e}")
        return
    logger.info("RXNFP generation complete.")

    # 4. Create the final dataframe
    n_features = descriptor_array.shape[1]
    feature_names = [f'rxnfp_{i}' for i in range(n_features)]
    
    result_df = pd.DataFrame(descriptor_array, columns=feature_names, index=valid_indices)
    
    result_df['temperature'] = df.loc[valid_indices, 'temperature'].values
    result_df['p1_ee'] = df.loc[valid_indices, 'p1_ee'].values
    
    for col in required_columns:
        if col in df.columns:
            result_df[col] = df.loc[valid_indices, col].values

    logger.info(f"Saving descriptors for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved descriptors to {output_path}")

    logger.info(f"Generated descriptor matrix with shape: {descriptor_array.shape}")
    logger.info(f"Number of valid reactions: {len(result_df)}")
    logger.info(f"Number of skipped reactions: {len(df) - len(result_df)}")

def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','michael_addition.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'michael_rxnfp_descriptors.csv')

    process_reaction_data(input_file, output_file)

if __name__ == "__main__":
    main()