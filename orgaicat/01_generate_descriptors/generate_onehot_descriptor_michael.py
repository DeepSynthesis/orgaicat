#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate one-hot encoded descriptors for chemical reactions.

This script processes a dataset of chemical reactions and generates one-hot
encodings for the catalyst, reactants, and solvent/additives. These are then
concatenated to form the final descriptor for each reaction.
"""

import os
import logging
import pandas as pd
import numpy as np

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_reaction_data(data_path, output_path):
    """
    Process reaction data to generate and save one-hot encoded descriptors.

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

    # Define the columns that will be converted to one-hot encodings
    columns_to_encode = [
        'cat_1_canonical_smiles', 
        'reactant_1_canonical_smiles',
        'reactant_2_canonical_smiles',
        'product_1_canonical_smiles',
        's12_a12_smiles'
    ]
    
    # Check if all required columns are present
    required_columns = columns_to_encode + [
        'temperature', 'p1_ee'
    ]
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    # Fill NaN values with a placeholder string to treat them as a distinct category
    df[columns_to_encode] = df[columns_to_encode].fillna('none')

    logger.info("Generating one-hot encoded descriptors...")

    # Generate one-hot encodings for each specified column and store them in a list
    encoded_parts = []
    for col in columns_to_encode:
        prefix = col.split('_')[0]
        dummies = pd.get_dummies(df[col], prefix=prefix)
        encoded_parts.append(dummies)
        logger.info(f"Generated {dummies.shape[1]} one-hot features for '{col}'")
        
    # Concatenate all the one-hot encoded dataframes horizontally
    onehot_features_df = pd.concat(encoded_parts, axis=1)
    
    logger.info(f"Total concatenated one-hot features: {onehot_features_df.shape[1]}")
    
    # Create the final result dataframe, starting with the one-hot features
    result_df = onehot_features_df
    
    # Add the temperature feature
    result_df['temperature'] = df['temperature']
    
    # Add the target variable (ee value)
    result_df['p1_ee'] = df['p1_ee']
    
    # Add original SMILES columns back for reference, ensuring data integrity
    for col in required_columns:
        if col in df.columns:
            result_df[col] = df[col]
    
    # Save the final dataframe to CSV
    logger.info(f"Saving descriptors for {len(result_df)} reactions to {output_path}")
    result_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved descriptors to {output_path}")
    
    # Print basic statistics
    logger.info(f"Final dataframe shape: {result_df.shape}")
    logger.info(f"Number of reactions processed: {len(result_df)}")

def main():
    """Main function to execute the descriptor generation process."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, '..', '..', 'data', 'isynth_data','michael_addition.xlsx')
    output_file = os.path.join(base_dir, '..', 'descriptors', 'michael_onehot_descriptors.csv')

    process_reaction_data(input_file, output_file)

if __name__ == "__main__":
    main()