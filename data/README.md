# Data Description

This directory contains the original experimental data used in the OrgAIcat study.

## Files

### iSynth Dataset

- `aldol_reaction.xlsx` - Aldol reaction data from literature curation
- `michael_addition.xlsx` - Michael addition reaction data from literature curation

### Validation Datasets

- `validation_in_house_acetone.xlsx` - In-house experimental data for acetone-based reactions
- `validation_in_house_hydroxyacetone.xlsx` - In-house experimental data for hydroxyacetone-based reactions  
- `validation_new_literature_aldol.xlsx` - Recently published aldol reactions for temporal validation
- `validation_new_literature_michael.xlsx` - Recently published michael reactions for temporal validation
- `validation_virtual_chemist.xlsx` - Virtual chemist optimization workflow data

## Data Format

All Excel files contain the following key columns:
- `cat_1_canonical_smiles` - Catalyst SMILES string
- `reactant_1_canonical_smiles` - First reactant SMILES string
- `reactant_2_canonical_smiles` - Second reactant SMILES string  
- `product_1_canonical_smiles` - Product SMILES string
- `s12_a12_smiles` - Solvent/additive SMILES string
- `temperature` - Reaction temperature (°C)
- `p1_ee` - Enantiomeric excess of the product (%)

## Usage

These files are automatically processed by the scripts in `01_generate_descriptors/` to create the molecular descriptors used for machine learning.
