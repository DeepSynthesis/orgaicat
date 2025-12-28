#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 3: Forward Prediction Screening Using OrganoAIcat Aldol Model

This script predicts enantioselectivity (ee%) for all catalysts using a pre-trained
10-fold ensemble model under standard reaction conditions.

Standard conditions:
- Temperature: 25°C
- Solvent: H2O
- Fixed aldol reaction (standard reactants and product)

Input files (from results/):
- step2_catalyst_clusters.csv: Catalyst library with cluster assignments

Output files (saved to results/):
- step3_predictions.csv: Predicted ee values for all catalysts
- step3_prediction_summary.json: Summary statistics
- step3_ee_distribution.png: Distribution of predicted ee values
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

# Suppress RDKit warnings
rdBase.DisableLog('rdApp.warning')

# ================================
# Configuration
# ================================

RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(RESULTS_DIR, 'step2_catalyst_clusters.csv')
MODEL_DIR = "../04_predict_validation/results/validation_aldol/model_artifacts"

# Standard reaction conditions
TEMPERATURE = 25.0  # °C
SOLVENT_SMILES = "O"  # H2O

# Fixed reaction (standard aldol reaction from training data)
REACTANT_1_SMILES = "CC(C1=CC=CC=C1)C=O"  # 2-phenylpropanal
REACTANT_2_SMILES = "COC(OC)C=O"  # Dimethoxymethyl aldehyde
PRODUCT_1_SMILES = "O[C@@H]([C@](C)(C1=CC=CC=C1)C=O)C(OC)OC"  # Aldol product

# Descriptor parameters (must match training)
ECFP_BITS = 1024
ECFP_RADIUS = 2

# ================================
# Helper Functions
# ================================

def standardize_smiles(smiles):
    """Standardize SMILES using RDKit canonical SMILES (largest fragment)."""
    if pd.isna(smiles) or not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Get largest fragment (removes salts)
        from rdkit.Chem.MolStandardize import rdMolStandardize
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)

        return Chem.MolToSmiles(mol, canonical=True)

    except:
        return None


def deltaG_to_ee(deltaG, temperature):
    """Convert ΔΔG (kcal/mol) to enantiomeric excess (%)."""
    R = 8.314  # J/(mol·K)
    T_kelvin = temperature + 273.15
    ratio_RS = np.exp(-deltaG * 1000 * 4.184 / (R * T_kelvin))
    ee = 100 * (ratio_RS - 1) / (ratio_RS + 1)
    return np.clip(ee, 0, 99.9)


def generate_molecular_descriptors(smiles, fp_gen, rdkit_desc_funcs):
    """
    Generate combined molecular descriptors (ECFP + MACCS + RDKit 2D).
    Handles multi-component SMILES (salts) by summing fingerprints and averaging properties.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    mols = [Chem.MolFromSmiles(s.strip()) for s in smiles.split('.')]
    mols = [m for m in mols if m is not None]

    if not mols:
        return None

    # Fingerprints (sum)
    ecfp_sum = np.sum([np.array(fp_gen.GetFingerprint(m)) for m in mols], axis=0)
    maccs_sum = np.sum([np.array(MACCSkeys.GenMACCSKeys(m)) for m in mols], axis=0)

    # RDKit 2D descriptors (average)
    rdkit_vals = [np.nan_to_num([f(m) for f in rdkit_desc_funcs], nan=0.0, posinf=0.0, neginf=0.0) for m in mols]
    rdkit_avg = np.mean(rdkit_vals, axis=0)

    return np.concatenate([ecfp_sum, maccs_sum, rdkit_avg])


def generate_reaction_descriptors(df, fp_gen, rdkit_desc_funcs, rdkit_desc_names):
    """
    Generate full reaction descriptor set for prediction.

    Descriptor structure (must match training):
    [cat_desc] + [solv_desc] + [diff_desc] + [temperature]
    where diff_desc = product_desc - (reactant1_desc + reactant2_desc)
    """
    final_vectors = []
    valid_indices = []

    for idx, row in df.iterrows():
        try:
            cat_desc = generate_molecular_descriptors(row['cat_1_canonical_smiles'], fp_gen, rdkit_desc_funcs)
            r1_desc = generate_molecular_descriptors(row['reactant_1_canonical_smiles'], fp_gen, rdkit_desc_funcs)
            r2_desc = generate_molecular_descriptors(row['reactant_2_canonical_smiles'], fp_gen, rdkit_desc_funcs)
            prod_desc = generate_molecular_descriptors(row['product_1_canonical_smiles'], fp_gen, rdkit_desc_funcs)
            solv_desc = generate_molecular_descriptors(row['s12_a12_smiles'], fp_gen, rdkit_desc_funcs)

            if any(d is None for d in [cat_desc, r1_desc, r2_desc, prod_desc, solv_desc]):
                continue

            diff_desc = prod_desc - (r1_desc + r2_desc)
            final_vector = np.concatenate([cat_desc, solv_desc, diff_desc, [row['temperature']]])
            final_vectors.append(final_vector)
            valid_indices.append(idx)

        except:
            continue

    # Create feature names
    molecular_block_names = ([f'ecfp_{i}' for i in range(ECFP_BITS)] +
                             [f'maccs_{i}' for i in range(167)] +
                             [f'rdkit_{name}' for name in rdkit_desc_names])

    feature_names = ([f'cat_{name}' for name in molecular_block_names] +
                    [f'solv_{name}' for name in molecular_block_names] +
                    [f'diff_{name}' for name in molecular_block_names] +
                    ['temperature'])

    result_df = pd.DataFrame(final_vectors, columns=feature_names)
    original_data_subset = df.loc[valid_indices].reset_index(drop=True)
    final_df = pd.concat([original_data_subset, result_df], axis=1)

    return final_df


# ================================
# Load Data
# ================================

print("\n" + "="*80)
print("STEP 3.1: LOADING CATALYST DATA")
print("="*80)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}\nPlease run step2_clustering.py first.")

df_catalysts = pd.read_csv(INPUT_FILE)
print(f"✓ Loaded catalyst library: {len(df_catalysts)} catalysts")
print(f"  Clusters: {df_catalysts['cluster_id'].nunique()}")

# ================================
# Standardize SMILES
# ================================

print("\n" + "="*80)
print("STEP 3.2: STANDARDIZING SMILES")
print("="*80)

# Standardize catalyst SMILES
df_catalysts['cat_smiles_std'] = df_catalysts['cat_smiles'].apply(standardize_smiles)
failed_cat = df_catalysts['cat_smiles_std'].isnull().sum()

if failed_cat > 0:
    print(f"⚠️  {failed_cat} catalyst SMILES failed standardization (will be dropped)")
    df_catalysts = df_catalysts.dropna(subset=['cat_smiles_std']).reset_index(drop=True)

print(f"✓ Valid catalysts: {len(df_catalysts)}")

# Standardize reaction components
reactant_1_std = standardize_smiles(REACTANT_1_SMILES)
reactant_2_std = standardize_smiles(REACTANT_2_SMILES)
product_1_std = standardize_smiles(PRODUCT_1_SMILES)
solvent_std = standardize_smiles(SOLVENT_SMILES)

print(f"\n✓ Standardized reaction components:")
print(f"  Reactant 1: {reactant_1_std}")
print(f"  Reactant 2: {reactant_2_std}")
print(f"  Product:    {product_1_std}")
print(f"  Solvent:    {solvent_std}")
print(f"  Temp:       {TEMPERATURE}°C")

# ================================
# Prepare Reaction DataFrame
# ================================

print("\n" + "="*80)
print("STEP 3.3: PREPARING REACTION DATA")
print("="*80)

df_reactions = pd.DataFrame({
    'cat_id': df_catalysts['cat_id'],
    'cat_smiles': df_catalysts['cat_smiles'],
    'cat_smiles_std': df_catalysts['cat_smiles_std'],
    'cluster_id': df_catalysts['cluster_id'],
    'cat_1_canonical_smiles': df_catalysts['cat_smiles_std'],
    'reactant_1_canonical_smiles': reactant_1_std,
    'reactant_2_canonical_smiles': reactant_2_std,
    'product_1_canonical_smiles': product_1_std,
    's12_a12_smiles': solvent_std,
    'temperature': TEMPERATURE
})

print(f"✓ Created reaction DataFrame: {len(df_reactions)} reactions")

# ================================
# Generate Descriptors
# ================================

print("\n" + "="*80)
print("STEP 3.4: GENERATING MOLECULAR DESCRIPTORS")
print("="*80)

fp_gen = GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS)
rdkit_desc_funcs = [func for _, func in Descriptors.descList]
rdkit_desc_names = [name for name, _ in Descriptors.descList]

print(f"Descriptor dimensions:")
print(f"  ECFP:      {ECFP_BITS} bits")
print(f"  MACCS:     167 bits")
print(f"  RDKit 2D:  {len(rdkit_desc_funcs)} descriptors")
print(f"  Total:     {ECFP_BITS + 167 + len(rdkit_desc_funcs)} per component")

print(f"\nGenerating descriptors (this may take a few minutes)...")

df_features = generate_reaction_descriptors(df_reactions, fp_gen, rdkit_desc_funcs, rdkit_desc_names)

n_valid = len(df_features)
n_failed = len(df_reactions) - n_valid

print(f"✓ Successfully generated descriptors for {n_valid} catalysts")
if n_failed > 0:
    print(f"⚠️  Failed: {n_failed} catalysts")

# ================================
# Load Pre-trained Models
# ================================

print("\n" + "="*80)
print("STEP 3.5: LOADING PRE-TRAINED MODELS")
print("="*80)

if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}\nPlease ensure the Aldol model has been trained.")

print(f"Model directory: {MODEL_DIR}")

# Load shared preprocessors
scaler = joblib.load(os.path.join(MODEL_DIR, "shared_scaler.joblib"))
with open(os.path.join(MODEL_DIR, "shared_features.json"), 'r') as f:
    final_features = json.load(f)
medians = joblib.load(os.path.join(MODEL_DIR, "shared_medians.joblib"))

print(f"✓ Loaded shared preprocessors")
print(f"  Expected features: {len(final_features)}")

# Load 10-fold ensemble models
models = []
for fold_idx in range(1, 11):
    model_path = os.path.join(MODEL_DIR, f"fold_{fold_idx}", "final_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    models.append(joblib.load(model_path))

print(f"✓ Loaded {len(models)}-fold ensemble models")

# ================================
# Prepare Features
# ================================

print("\n" + "="*80)
print("STEP 3.6: PREPARING FEATURES FOR PREDICTION")
print("="*80)

# Handle duplicate columns
if len(df_features.columns) != len(set(df_features.columns)):
    print("⚠️  Removing duplicate column names...")
    df_features = df_features.loc[:, ~df_features.columns.duplicated()]

# Select required features
df_features_clean = df_features[final_features].copy()

# Fill missing values
for feat in final_features:
    if feat in medians.index:
        df_features_clean[feat] = df_features_clean[feat].fillna(medians[feat])

df_features_clean = df_features_clean.fillna(0)

# Convert to array and scale
X_test = df_features_clean.values
X_test_scaled = scaler.transform(X_test)

print(f"✓ Feature matrix prepared: {X_test_scaled.shape}")

# ================================
# Run Ensemble Prediction
# ================================

print("\n" + "="*80)
print("STEP 3.7: RUNNING ENSEMBLE PREDICTION")
print("="*80)

print(f"Predicting ΔΔG for {len(X_test_scaled)} catalysts using {len(models)}-fold ensemble...")

# Collect predictions from all folds
all_fold_predictions_dg = []

for fold_idx, model in enumerate(models, 1):
    y_pred_dg = model.predict(X_test_scaled)
    all_fold_predictions_dg.append(y_pred_dg)
    print(f"  ✓ Fold {fold_idx:2d} completed")

# Ensemble average
ensemble_pred_dg = np.mean(np.array(all_fold_predictions_dg), axis=0)

# Convert ΔΔG to ee
temp_array = np.full(len(ensemble_pred_dg), TEMPERATURE)
ensemble_pred_ee = deltaG_to_ee(ensemble_pred_dg, temp_array)

print(f"\n✓ Ensemble prediction completed")

# ================================
# Compile Results
# ================================

print("\n" + "="*80)
print("STEP 3.8: COMPILING RESULTS")
print("="*80)

df_results = df_features[['cat_id', 'cat_smiles', 'cat_smiles_std', 'cluster_id']].copy()
df_results['predicted_deltaG'] = ensemble_pred_dg
df_results['predicted_ee'] = ensemble_pred_ee
df_results['temperature'] = TEMPERATURE
df_results['solvent'] = SOLVENT_SMILES

# Add individual fold predictions
for fold_idx, pred_dg in enumerate(all_fold_predictions_dg, 1):
    pred_ee = deltaG_to_ee(pred_dg, temp_array)
    df_results[f'predicted_ee_fold{fold_idx}'] = pred_ee

print(f"✓ Results compiled for {len(df_results)} catalysts")

# ================================
# Save Results
# ================================

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save predictions
output_csv = os.path.join(RESULTS_DIR, 'step3_predictions.csv')
df_results.to_csv(output_csv, index=False)
print(f"✓ Saved: {output_csv}")

# Save summary
summary = {
    'n_catalysts': len(df_results),
    'n_clusters': int(df_results['cluster_id'].nunique()),
    'temperature': TEMPERATURE,
    'solvent': SOLVENT_SMILES,
    'predicted_ee_mean': float(df_results['predicted_ee'].mean()),
    'predicted_ee_std': float(df_results['predicted_ee'].std()),
    'predicted_ee_min': float(df_results['predicted_ee'].min()),
    'predicted_ee_max': float(df_results['predicted_ee'].max()),
    'predicted_ee_median': float(df_results['predicted_ee'].median())
}

output_json = os.path.join(RESULTS_DIR, 'step3_prediction_summary.json')
with open(output_json, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved: {output_json}")

# Visualize ee distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Histogram
axes[0].hist(df_results['predicted_ee'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].axvline(x=summary['predicted_ee_mean'], color='red', linestyle='--', linewidth=2, label=f"Mean: {summary['predicted_ee_mean']:.2f}%")
axes[0].set_xlabel('Predicted ee (%)', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Distribution of Predicted Enantioselectivity', fontsize=13, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3, axis='y')

# Right: Box plot by cluster
cluster_order = sorted(df_results['cluster_id'].unique())
cluster_data = [df_results[df_results['cluster_id'] == c]['predicted_ee'].values for c in cluster_order]

bp = axes[1].boxplot(cluster_data, labels=cluster_order, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightblue')
    patch.set_alpha(0.7)

axes[1].set_xlabel('Cluster ID', fontsize=12)
axes[1].set_ylabel('Predicted ee (%)', fontsize=12)
axes[1].set_title('ee Distribution by Cluster', fontsize=13, fontweight='bold')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
output_png = os.path.join(RESULTS_DIR, 'step3_ee_distribution.png')
plt.savefig(output_png, dpi=150)
print(f"✓ Saved: {output_png}")
plt.close()

# ================================
# Summary
# ================================

print("\n" + "="*80)
print("STEP 3 COMPLETE")
print("="*80)
print(f"✓ Catalysts predicted:  {summary['n_catalysts']}")
print(f"✓ Clusters:             {summary['n_clusters']}")
print(f"\nPredicted ee (%) statistics:")
print(f"  Mean:   {summary['predicted_ee_mean']:.2f}%")
print(f"  Std:    {summary['predicted_ee_std']:.2f}%")
print(f"  Min:    {summary['predicted_ee_min']:.2f}%")
print(f"  Max:    {summary['predicted_ee_max']:.2f}%")
print(f"  Median: {summary['predicted_ee_median']:.2f}%")
print(f"\nOutputs:")
print(f"  1. {output_csv}")
print(f"  2. {output_json}")
print(f"  3. {output_png}")
print(f"\nNext: Run step4_commercial_selection.py")
print("="*80 + "\n")
