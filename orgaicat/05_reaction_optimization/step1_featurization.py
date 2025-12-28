#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 1: Catalyst Featurization and Dimensionality Reduction

Loads catalyst library, generates molecular descriptors, and applies dimensionality reduction.

Input:
  - data/catalyst_library.csv (pre-built catalyst library)

Outputs:
  - step1_catalyst_library.csv (catalyst library with UMAP coordinates)
  - step1_features_highdim.npy (standardized features)
  - step1_features_pca.npy (PCA-reduced features)
  - step1_umap_projection.png (visualization)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap

# Configuration
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Featurization parameters
ECFP_BITS = 2048
ECFP_RADIUS = 2
PCA_N_COMPONENTS = 30
UMAP_N_COMPONENTS = 2
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
RANDOM_SEED = 42

# Helper Functions
def smiles_to_mol(smiles):
    """Convert SMILES to RDKit Mol object."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


def generate_molecular_descriptors(smiles, fp_gen, rdkit_desc_funcs):
    """
    Generate molecular descriptors (ECFP + MACCS + RDKit 2D).
    For multi-component SMILES: sum fingerprints, average physicochemical properties.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    smiles = smiles.strip()

    # Parse multi-component SMILES
    mols = [smiles_to_mol(s.strip()) for s in smiles.split('.')]
    mols = [m for m in mols if m is not None]

    if not mols:
        return None

    # ECFP fingerprints (sum)
    ecfp_sum = np.zeros(ECFP_BITS, dtype=int)
    for mol in mols:
        ecfp_sum += np.array(fp_gen.GetFingerprint(mol))

    # MACCS fingerprints (sum)
    maccs_sum = np.zeros(167, dtype=int)
    for mol in mols:
        maccs_sum += np.array(MACCSkeys.GenMACCSKeys(mol))

    # RDKit 2D descriptors (average)
    rdkit_desc_list = []
    for mol in mols:
        desc_vals = [f(mol) for f in rdkit_desc_funcs]
        desc_vals = np.nan_to_num(desc_vals, nan=0.0, posinf=0.0, neginf=0.0)
        rdkit_desc_list.append(desc_vals)

    rdkit_desc_avg = np.mean(rdkit_desc_list, axis=0)

    # Concatenate all descriptors
    combined = np.concatenate([ecfp_sum, maccs_sum, rdkit_desc_avg])

    return combined


# Step 1.1: Load Catalyst Library

print("\n" + "="*80)
print("STEP 1.1: LOAD CATALYST LIBRARY")
print("="*80)

input_file = 'data/catalyst_library.csv'

if not os.path.exists(input_file):
    raise FileNotFoundError(
        f"Catalyst library not found: {input_file}\n"
        f"Please run step0_build_library.py first to generate this file."
    )

df_catalysts = pd.read_csv(input_file)

print(f"✓ Loaded catalyst library: {input_file}")
print(f"  Total catalysts: {len(df_catalysts)}")
print(f"  Columns: {list(df_catalysts.columns)}")

# Verify required columns
required_cols = ['cat_id', 'cat_smiles']
missing_cols = [col for col in required_cols if col not in df_catalysts.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Step 1.2: Featurization

print("\n" + "="*80)
print("STEP 1.2: MOLECULAR FEATURIZATION")
print("="*80)

fp_gen = AllChem.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS)
rdkit_desc_funcs = [desc[1] for desc in Descriptors._descList]

print(f"\nDescriptors: ECFP ({ECFP_BITS}), MACCS (167), RDKit 2D ({len(rdkit_desc_funcs)})")
print(f"Featurizing {len(df_catalysts)} catalysts...")

df_catalysts['features'] = df_catalysts['cat_smiles'].apply(
    lambda s: generate_molecular_descriptors(s, fp_gen, rdkit_desc_funcs)
)

failed_mask = df_catalysts['features'].isnull()
n_failed = failed_mask.sum()

if n_failed > 0:
    print(f"\n⚠️  {n_failed} catalysts failed featurization")
    df_catalysts = df_catalysts.dropna(subset=['features'])

X_features = np.stack(df_catalysts['features'].values).astype(np.float64)

print(f"✓ Featurization complete: {X_features.shape}")

# Step 1.3: Preprocessing

print("\n" + "="*80)
print("STEP 1.3: FEATURE PREPROCESSING")
print("="*80)

nan_count = np.count_nonzero(np.isnan(X_features))
inf_count = np.count_nonzero(np.isinf(X_features))

if nan_count > 0 or inf_count > 0:
    print(f"⚠️  Replacing {nan_count} NaN and {inf_count} Inf values")
    X_features = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0)

print("Applying z-score standardization...")
scaler = StandardScaler()
X_features_scaled = scaler.fit_transform(X_features)
print(f"✓ Standardization complete")

# Step 1.4: PCA Reduction

print("\n" + "="*80)
print("STEP 1.4: PCA DIMENSIONALITY REDUCTION")
print("="*80)

pca = PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_features_scaled)

variance_explained = pca.explained_variance_ratio_.sum()
print(f"✓ PCA: {X_features_scaled.shape[1]}D → {PCA_N_COMPONENTS}D ({variance_explained*100:.2f}% variance)")

# Step 1.5: UMAP Reduction

print("\n" + "="*80)
print("STEP 1.5: UMAP DIMENSIONALITY REDUCTION")
print("="*80)

reducer = umap.UMAP(
    n_components=UMAP_N_COMPONENTS,
    n_neighbors=UMAP_N_NEIGHBORS,
    min_dist=UMAP_MIN_DIST,
    metric='euclidean',
    random_state=RANDOM_SEED
)

umap_embeddings = reducer.fit_transform(X_pca)
print(f"✓ UMAP: {PCA_N_COMPONENTS}D → {UMAP_N_COMPONENTS}D")

df_catalysts['UMAP_1'] = umap_embeddings[:, 0]
df_catalysts['UMAP_2'] = umap_embeddings[:, 1]
df_catalysts = df_catalysts.drop(columns=['features'])

# Save Results

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

output_csv = os.path.join(RESULTS_DIR, 'step1_catalyst_library.csv')
df_catalysts.to_csv(output_csv, index=False)
print(f"✓ Saved: {output_csv}")

output_npy_highdim = os.path.join(RESULTS_DIR, 'step1_features_highdim.npy')
np.save(output_npy_highdim, X_features_scaled)
print(f"✓ Saved: {output_npy_highdim}")

output_npy_pca = os.path.join(RESULTS_DIR, 'step1_features_pca.npy')
np.save(output_npy_pca, X_pca)
print(f"✓ Saved: {output_npy_pca}")

# Visualization
fig, ax = plt.subplots(figsize=(10, 8))

scatter = ax.scatter(
    df_catalysts['UMAP_1'],
    df_catalysts['UMAP_2'],
    s=20,
    alpha=0.6,
    c='steelblue',
    edgecolors='black',
    linewidths=0.3
)

ax.set_xlabel('UMAP Dimension 1', fontsize=12)
ax.set_ylabel('UMAP Dimension 2', fontsize=12)
ax.set_title(f'UMAP Projection of Catalyst Library (n={len(df_catalysts)})',
             fontsize=13, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--')

plt.tight_layout()
output_png = os.path.join(RESULTS_DIR, 'step1_umap_projection.png')
plt.savefig(output_png, dpi=150)
print(f"✓ Saved: {output_png}")
plt.close()

print("\n" + "="*80)
print("STEP 1 COMPLETE")
print("="*80)
print(f"✓ Total catalysts: {len(df_catalysts)}")
print(f"✓ Next: Run step2_clustering.py")
print("="*80 + "\n")
