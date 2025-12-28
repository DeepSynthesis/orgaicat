#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 4: Commercial Catalyst Selection Strategy

This script implements a data-driven selection strategy to identify the most promising
commercial catalysts for experimental validation based on:
1. Predicted performance (ee%)
2. Structural diversity (cluster representation)

Selection Rules:
- Rule 1: Top 10 commercial catalysts (by predicted ee) → ALL selected
- Rule 2: Best catalyst from each cluster → selected (if not already in)

Input files:
- data/commercial_catalysts_updated_v2.xlsx: Commercial catalyst list
- results/step3_predictions.csv: Predicted ee for all catalysts

Output files (saved to results/):
- step4_commercial_predictions.csv: Commercial catalysts with predictions and rankings
- step4_selected_catalysts.csv: Final selection for experimental validation
- step4_cluster_analysis.csv: Cluster-level performance analysis
- step4_selection_report.md: Comprehensive selection report
- step4_selection_visualization.png: Visual summary of selection
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem

# ================================
# Configuration
# ================================

RESULTS_DIR = 'results'
COMMERCIAL_FILE = 'data/commercial_catalysts.xlsx'
PREDICTIONS_FILE = os.path.join(RESULTS_DIR, 'step3_predictions.csv')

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

        from rdkit.Chem.MolStandardize import rdMolStandardize
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)

        return Chem.MolToSmiles(mol, canonical=True)

    except:
        return None


# ================================
# Load Data
# ================================

print("\n" + "="*80)
print("STEP 4.1: LOADING DATA")
print("="*80)

# Load commercial catalyst list
if not os.path.exists(COMMERCIAL_FILE):
    raise FileNotFoundError(f"Commercial catalyst file not found: {COMMERCIAL_FILE}")

df_commercial_raw = pd.read_excel(COMMERCIAL_FILE)
print(f"✓ Loaded commercial catalyst list: {len(df_commercial_raw)} catalysts")

# Load predictions
if not os.path.exists(PREDICTIONS_FILE):
    raise FileNotFoundError(f"Predictions file not found: {PREDICTIONS_FILE}\nPlease run step3_forward_prediction.py first.")

df_predictions = pd.read_csv(PREDICTIONS_FILE)
print(f"✓ Loaded predictions: {len(df_predictions)} catalysts")

# Check for duplicates (should not exist if step1 was run correctly)
# Note: Duplicates can occur if the original catalyst library had different SMILES
# representing the same molecule (e.g., different atom numbering)
n_duplicates = len(df_predictions) - df_predictions['cat_smiles_std'].nunique()
if n_duplicates > 0:
    print(f"⚠️  Found {n_duplicates} duplicate SMILES in predictions")
    print(f"   This indicates the original library had non-canonical SMILES")
    print(f"   Keeping highest ee for each unique structure...")
    df_predictions = df_predictions.sort_values('predicted_ee', ascending=False).drop_duplicates(
        subset='cat_smiles_std', keep='first'
    ).reset_index(drop=True)
    print(f"✓ Deduplicated predictions: {len(df_predictions)} unique catalysts")

# ================================
# Standardize and Match
# ================================

print("\n" + "="*80)
print("STEP 4.2: MATCHING COMMERCIAL CATALYSTS WITH PREDICTIONS")
print("="*80)

# Standardize commercial SMILES
df_commercial_raw['cat_smiles_std'] = df_commercial_raw['cat_smiles'].apply(standardize_smiles)
df_commercial_raw = df_commercial_raw.dropna(subset=['cat_smiles_std']).reset_index(drop=True)

print(f"✓ Standardized commercial SMILES: {len(df_commercial_raw)} valid")

# Deduplicate commercial SMILES (in case there are duplicates in the input file)
n_dup_comm = len(df_commercial_raw) - df_commercial_raw['cat_smiles_std'].nunique()
if n_dup_comm > 0:
    print(f"⚠️  Found {n_dup_comm} duplicate SMILES in commercial list, removing duplicates")
    df_commercial_raw = df_commercial_raw.drop_duplicates(subset='cat_smiles_std', keep='first').reset_index(drop=True)

# Match with predictions
df_commercial = df_commercial_raw.merge(
    df_predictions[['cat_smiles_std', 'cluster_id', 'predicted_deltaG', 'predicted_ee']],
    on='cat_smiles_std',
    how='inner'
)

print(f"✓ Matched commercial catalysts with predictions: {len(df_commercial)}")

if len(df_commercial) == 0:
    raise ValueError("No commercial catalysts matched with predictions. Check SMILES standardization.")

# ================================
# Rank Commercial Catalysts
# ================================

print("\n" + "="*80)
print("STEP 4.3: RANKING COMMERCIAL CATALYSTS")
print("="*80)

# Sort by predicted ee (descending)
df_commercial = df_commercial.sort_values('predicted_ee', ascending=False).reset_index(drop=True)
df_commercial['commercial_rank'] = range(1, len(df_commercial) + 1)

print(f"✓ Ranked {len(df_commercial)} commercial catalysts by predicted ee")
print(f"\nTop 5 commercial catalysts:")
print(df_commercial[['commercial_rank', 'cat_smiles_std', 'cluster_id', 'predicted_ee']].head().to_string(index=False))

# ================================
# Apply Selection Strategy
# ================================

print("\n" + "="*80)
print("STEP 4.4: APPLYING SELECTION STRATEGY")
print("="*80)

print("\nSelection Rules:")
print("  Rule 1: Top 10 commercial catalysts (by predicted ee) → ALL selected")
print("  Rule 2: Best from each cluster → selected (if not already in)")

selected_catalysts = []
selected_smiles = set()

# Rule 1: Select Top 10
print("\n✓ Rule 1: Selecting Top 10 commercial catalysts...")

top10 = df_commercial.head(10)

for idx, row in top10.iterrows():
    selected_catalysts.append({
        'cat_smiles_std': row['cat_smiles_std'],
        'cat_smiles': row['cat_smiles'],
        'cluster_id': int(row['cluster_id']),
        'predicted_ee': row['predicted_ee'],
        'commercial_rank': int(row['commercial_rank']),
        'selection_reason': 'Top 10'
    })
    selected_smiles.add(row['cat_smiles_std'])

print(f"  Added {len(selected_catalysts)} catalysts from Top 10")

# Rule 2: Select best from each cluster
print("\n✓ Rule 2: Selecting best from each cluster...")

n_added = 0
for cluster_id in sorted(df_commercial['cluster_id'].unique()):
    cluster_cats = df_commercial[df_commercial['cluster_id'] == cluster_id].sort_values('predicted_ee', ascending=False)

    if len(cluster_cats) > 0:
        best = cluster_cats.iloc[0]

        # Add if not already selected
        if best['cat_smiles_std'] not in selected_smiles:
            selected_catalysts.append({
                'cat_smiles_std': best['cat_smiles_std'],
                'cat_smiles': best['cat_smiles'],
                'cluster_id': int(best['cluster_id']),
                'predicted_ee': best['predicted_ee'],
                'commercial_rank': int(best['commercial_rank']),
                'selection_reason': 'Best in cluster'
            })
            selected_smiles.add(best['cat_smiles_std'])
            n_added += 1

print(f"  Added {n_added} additional catalysts (not in Top 10)")

# Create DataFrame
df_selected = pd.DataFrame(selected_catalysts)
df_selected = df_selected.sort_values('predicted_ee', ascending=False).reset_index(drop=True)

# Update selection reason for catalysts that satisfy both rules
for idx, row in df_selected.iterrows():
    cluster_cats = df_commercial[df_commercial['cluster_id'] == row['cluster_id']].sort_values('predicted_ee', ascending=False)
    is_best_in_cluster = (cluster_cats.iloc[0]['cat_smiles_std'] == row['cat_smiles_std'])

    if row['selection_reason'] == 'Top 10' and is_best_in_cluster:
        df_selected.at[idx, 'selection_reason'] = 'Top 10 + Best in cluster'

# ================================
# Cluster Analysis
# ================================

print("\n" + "="*80)
print("STEP 4.5: CLUSTER ANALYSIS")
print("="*80)

# Analyze all clusters with commercial catalysts
cluster_stats = []

for cluster_id in sorted(df_commercial['cluster_id'].unique()):
    cluster_all = df_predictions[df_predictions['cluster_id'] == cluster_id]
    cluster_commercial = df_commercial[df_commercial['cluster_id'] == cluster_id]
    cluster_selected = df_selected[df_selected['cluster_id'] == cluster_id]

    stats = {
        'cluster_id': int(cluster_id),
        'total_catalysts': len(cluster_all),
        'commercial_catalysts': len(cluster_commercial),
        'selected_catalysts': len(cluster_selected),
        'cluster_mean_ee': cluster_all['predicted_ee'].mean(),
        'cluster_std_ee': cluster_all['predicted_ee'].std(),
        'commercial_mean_ee': cluster_commercial['predicted_ee'].mean() if len(cluster_commercial) > 0 else np.nan,
        'commercial_best_ee': cluster_commercial['predicted_ee'].max() if len(cluster_commercial) > 0 else np.nan,
        'selected_best_ee': cluster_selected['predicted_ee'].max() if len(cluster_selected) > 0 else np.nan
    }

    cluster_stats.append(stats)

df_cluster_analysis = pd.DataFrame(cluster_stats)
df_cluster_analysis = df_cluster_analysis.sort_values('commercial_best_ee', ascending=False, na_position='last')

print(f"✓ Analyzed {len(df_cluster_analysis)} clusters with commercial catalysts")
print(f"\nTop 5 clusters by commercial catalyst performance:")
print(df_cluster_analysis[['cluster_id', 'commercial_catalysts', 'selected_catalysts', 'commercial_best_ee']].head().to_string(index=False))

# ================================
# Validation
# ================================

print("\n" + "="*80)
print("STEP 4.6: VALIDATING SELECTION STRATEGY")
print("="*80)

# Check Rule 1
top10_smiles = set(df_commercial.head(10)['cat_smiles_std'].values)
final_smiles = set(df_selected['cat_smiles_std'].values)

if top10_smiles.issubset(final_smiles):
    print("✓ Rule 1 validated: All Top 10 commercial catalysts are selected")
else:
    missing = top10_smiles - final_smiles
    print(f"✗ Rule 1 FAILED: {len(missing)} catalysts from Top 10 are missing")

# Check Rule 2
all_clusters_covered = True
for cluster_id in df_commercial['cluster_id'].unique():
    cluster_cats = df_commercial[df_commercial['cluster_id'] == cluster_id].sort_values('predicted_ee', ascending=False)
    best_smiles = cluster_cats.iloc[0]['cat_smiles_std']

    if best_smiles not in final_smiles:
        print(f"✗ Cluster {cluster_id}: Best catalyst NOT selected")
        all_clusters_covered = False

if all_clusters_covered:
    print(f"✓ Rule 2 validated: Best from all {df_commercial['cluster_id'].nunique()} clusters selected")

# ================================
# Save Results
# ================================

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save commercial predictions with rankings
output_commercial = os.path.join(RESULTS_DIR, 'step4_commercial_predictions.csv')
df_commercial.to_csv(output_commercial, index=False)
print(f"✓ Saved: {output_commercial}")

# Save selected catalysts
output_selected = os.path.join(RESULTS_DIR, 'step4_selected_catalysts.csv')
df_selected.to_csv(output_selected, index=False)
print(f"✓ Saved: {output_selected}")

# Save cluster analysis
output_cluster = os.path.join(RESULTS_DIR, 'step4_cluster_analysis.csv')
df_cluster_analysis.to_csv(output_cluster, index=False)
print(f"✓ Saved: {output_cluster}")

# ================================
# Generate Detailed Excel Table
# ================================

print("\n" + "="*80)
print("GENERATING DETAILED EXCEL TABLE")
print("="*80)

# Create detailed nested table similar to step5_detailed_nested_table_formatted.xlsx
detailed_rows = []

# Sort clusters by commercial_best_ee (descending)
for rank, (_, cluster_row) in enumerate(df_cluster_analysis.iterrows(), 1):
    cluster_id = int(cluster_row['cluster_id'])

    # Get all predictions for this cluster
    cluster_all = df_predictions[df_predictions['cluster_id'] == cluster_id]

    # Get commercial catalysts for this cluster
    cluster_commercial = df_commercial[df_commercial['cluster_id'] == cluster_id].sort_values(
        'predicted_ee', ascending=False
    )

    # Add cluster summary row
    detailed_rows.append({
        'Type': 'CLUSTER',
        'Cluster_ID': cluster_id,
        'Rank': rank,
        'Total_Size': len(cluster_all),
        'N_Commercial': len(cluster_commercial),
        'Quality_Score': cluster_row['commercial_best_ee'],  # Use best ee as quality score
        'Mean_ee': cluster_row['cluster_mean_ee'],
        'Std': cluster_row['cluster_std_ee'],
        'Min_ee': cluster_all['predicted_ee'].min(),
        'Max_ee': cluster_all['predicted_ee'].max(),
        'Cat_SMILES': '',
        'Predicted_ee': np.nan,
        'Overall_Rank': np.nan,
        'Commercial_Rank': np.nan,
        'Is_Selected': False
    })

    # Add commercial catalysts for this cluster
    for _, cat in cluster_commercial.iterrows():
        is_selected = cat['cat_smiles_std'] in set(df_selected['cat_smiles_std'])

        # Get overall rank (rank among all predictions)
        overall_rank = df_predictions[
            df_predictions['cat_smiles_std'] == cat['cat_smiles_std']
        ].index[0] + 1 if len(df_predictions[df_predictions['cat_smiles_std'] == cat['cat_smiles_std']]) > 0 else np.nan

        detailed_rows.append({
            'Type': 'CATALYST',
            'Cluster_ID': cluster_id,
            'Rank': rank,
            'Total_Size': np.nan,
            'N_Commercial': np.nan,
            'Quality_Score': np.nan,
            'Mean_ee': np.nan,
            'Std': np.nan,
            'Min_ee': np.nan,
            'Max_ee': np.nan,
            'Cat_SMILES': cat['cat_smiles_std'],
            'Predicted_ee': cat['predicted_ee'],
            'Overall_Rank': overall_rank,
            'Commercial_Rank': int(cat['commercial_rank']),
            'Is_Selected': is_selected
        })

df_detailed = pd.DataFrame(detailed_rows)

# Save to Excel with formatting
output_excel = os.path.join(RESULTS_DIR, 'step4_detailed_nested_table.xlsx')

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    # Write to Excel
    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        df_detailed.to_excel(writer, sheet_name='Detailed_Table', index=False)

        # Get workbook and worksheet
        workbook = writer.book
        worksheet = writer.sheets['Detailed_Table']

        # Define styles
        cluster_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')
        selected_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
        header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF')
        bold_font = Font(bold=True)
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )

        # Format header row
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border

        # Format data rows
        for row_idx, row in enumerate(worksheet.iter_rows(min_row=2, max_row=worksheet.max_row), 2):
            row_type = worksheet.cell(row_idx, 1).value
            is_selected = worksheet.cell(row_idx, 15).value

            for cell in row:
                cell.border = border
                cell.alignment = Alignment(horizontal='left', vertical='center')

                # Apply cluster row style
                if row_type == 'CLUSTER':
                    cell.fill = cluster_fill
                    cell.font = bold_font

                # Highlight selected catalysts
                elif row_type == 'CATALYST' and is_selected:
                    cell.fill = selected_fill

        # Adjust column widths
        worksheet.column_dimensions['A'].width = 10  # Type
        worksheet.column_dimensions['B'].width = 12  # Cluster_ID
        worksheet.column_dimensions['C'].width = 8   # Rank
        worksheet.column_dimensions['D'].width = 12  # Total_Size
        worksheet.column_dimensions['E'].width = 14  # N_Commercial
        worksheet.column_dimensions['F'].width = 14  # Quality_Score
        worksheet.column_dimensions['G'].width = 10  # Mean_ee
        worksheet.column_dimensions['H'].width = 8   # Std
        worksheet.column_dimensions['I'].width = 10  # Min_ee
        worksheet.column_dimensions['J'].width = 10  # Max_ee
        worksheet.column_dimensions['K'].width = 50  # Cat_SMILES
        worksheet.column_dimensions['L'].width = 14  # Predicted_ee
        worksheet.column_dimensions['M'].width = 14  # Overall_Rank
        worksheet.column_dimensions['N'].width = 16  # Commercial_Rank
        worksheet.column_dimensions['O'].width = 12  # Is_Selected

    print(f"✓ Saved: {output_excel}")

except ImportError:
    # Fallback: save without formatting if openpyxl is not available
    df_detailed.to_excel(output_excel, sheet_name='Detailed_Table', index=False)
    print(f"✓ Saved: {output_excel} (without formatting - openpyxl not available)")

except Exception as e:
    print(f"⚠️  Could not create Excel file: {e}")
    print(f"   Saving as CSV instead...")
    df_detailed.to_csv(output_excel.replace('.xlsx', '.csv'), index=False)
    print(f"✓ Saved: {output_excel.replace('.xlsx', '.csv')}")

# ================================
# Generate Report
# ================================

print("\n" + "="*80)
print("GENERATING SELECTION REPORT")
print("="*80)

report = []
report.append("# Commercial Catalyst Selection Report\n")
report.append(f"## Summary\n")
report.append(f"- **Total commercial catalysts**: {len(df_commercial)}\n")
report.append(f"- **Selected for experimental validation**: {len(df_selected)}\n")
report.append(f"- **Clusters covered**: {df_selected['cluster_id'].nunique()}/{df_commercial['cluster_id'].nunique()}\n")
report.append(f"- **Average predicted ee (selected)**: {df_selected['predicted_ee'].mean():.2f}%\n")
report.append(f"- **ee range (selected)**: {df_selected['predicted_ee'].min():.2f}% - {df_selected['predicted_ee'].max():.2f}%\n")

report.append(f"\n## Selection Strategy\n")
report.append(f"**Rule 1**: Top 10 commercial catalysts (by predicted ee) → ALL selected\n")
report.append(f"**Rule 2**: Best catalyst from each cluster → selected (if not already in)\n")

report.append(f"\n## Selected Catalysts ({len(df_selected)} total)\n")
report.append(f"\n| Rank | Cluster | Predicted ee (%) | Commercial Rank | Selection Reason | SMILES |\n")
report.append(f"|------|---------|------------------|-----------------|------------------|--------|\n")

for i, row in df_selected.iterrows():
    smiles_short = row['cat_smiles_std'][:40] + "..." if len(row['cat_smiles_std']) > 40 else row['cat_smiles_std']
    report.append(f"| {i+1} | C{row['cluster_id']} | {row['predicted_ee']:.2f} | #{row['commercial_rank']} | {row['selection_reason']} | `{smiles_short}` |\n")

report.append(f"\n## Cluster Breakdown\n")
report.append(f"\n| Cluster | Total Cats | Commercial | Selected | Best ee (%) |\n")
report.append(f"|---------|------------|------------|----------|-------------|\n")

for _, row in df_cluster_analysis.head(10).iterrows():
    report.append(f"| C{row['cluster_id']} | {row['total_catalysts']} | {row['commercial_catalysts']} | {row['selected_catalysts']} | {row['commercial_best_ee']:.2f} |\n")

report.append(f"\n## Experimental Validation Recommendations\n")
report.append(f"\n**Priority 1 (High performance)**: Top 5 catalysts\n")
for i, row in df_selected.head(5).iterrows():
    report.append(f"- C{row['cluster_id']} #{row['commercial_rank']}: {row['predicted_ee']:.2f}% ee\n")

report.append(f"\n**Priority 2 (Diversity)**: Best from underrepresented clusters\n")
low_commercial = df_cluster_analysis[df_cluster_analysis['commercial_catalysts'] <= 2].head(3)
for _, row in low_commercial.iterrows():
    selected = df_selected[df_selected['cluster_id'] == row['cluster_id']]
    if len(selected) > 0:
        cat = selected.iloc[0]
        report.append(f"- C{cat['cluster_id']} #{cat['commercial_rank']}: {cat['predicted_ee']:.2f}% ee (only {row['commercial_catalysts']} commercial available)\n")

output_report = os.path.join(RESULTS_DIR, 'step4_selection_report.md')
with open(output_report, 'w') as f:
    f.writelines(report)
print(f"✓ Saved: {output_report}")

# ================================
# Visualization
# ================================

print("\n" + "="*80)
print("GENERATING VISUALIZATION")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Selection overview
cluster_ids = df_selected['cluster_id'].value_counts().sort_index()
axes[0, 0].bar(cluster_ids.index, cluster_ids.values, color='steelblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Cluster ID', fontsize=11)
axes[0, 0].set_ylabel('Number of Selected Catalysts', fontsize=11)
axes[0, 0].set_title(f'Selected Catalysts by Cluster (Total: {len(df_selected)})', fontsize=12, fontweight='bold')
axes[0, 0].grid(alpha=0.3, axis='y')

# Plot 2: ee distribution
axes[0, 1].hist(df_commercial['predicted_ee'], bins=30, color='lightgray', edgecolor='black', alpha=0.7, label='All Commercial')
axes[0, 1].hist(df_selected['predicted_ee'], bins=30, color='steelblue', edgecolor='black', alpha=0.7, label='Selected')
axes[0, 1].axvline(x=df_selected['predicted_ee'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean (selected): {df_selected['predicted_ee'].mean():.2f}%")
axes[0, 1].set_xlabel('Predicted ee (%)', fontsize=11)
axes[0, 1].set_ylabel('Frequency', fontsize=11)
axes[0, 1].set_title('ee Distribution: All vs Selected', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3, axis='y')

# Plot 3: Cluster performance
top_clusters = df_cluster_analysis.head(10)
x_pos = np.arange(len(top_clusters))
axes[1, 0].barh(x_pos, top_clusters['commercial_best_ee'], color='forestgreen', edgecolor='black', alpha=0.7)
axes[1, 0].set_yticks(x_pos)
axes[1, 0].set_yticklabels([f"C{c}" for c in top_clusters['cluster_id']])
axes[1, 0].set_xlabel('Best Predicted ee (%)', fontsize=11)
axes[1, 0].set_ylabel('Cluster ID', fontsize=11)
axes[1, 0].set_title('Top 10 Clusters by Commercial Catalyst Performance', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3, axis='x')

# Plot 4: Selection summary table
axes[1, 1].axis('off')
summary_text = [
    f"Selection Summary",
    f"",
    f"Total Commercial Catalysts: {len(df_commercial)}",
    f"Selected for Validation: {len(df_selected)}",
    f"",
    f"Selection Rules:",
    f"  • Top 10 by ee: All selected",
    f"  • Best from each cluster: All selected",
    f"",
    f"Performance:",
    f"  • Mean ee: {df_selected['predicted_ee'].mean():.2f}%",
    f"  • Range: {df_selected['predicted_ee'].min():.2f}% - {df_selected['predicted_ee'].max():.2f}%",
    f"",
    f"Diversity:",
    f"  • Clusters covered: {df_selected['cluster_id'].nunique()}/{df_commercial['cluster_id'].nunique()}",
    f"  • {(df_selected['cluster_id'].nunique()/df_commercial['cluster_id'].nunique()*100):.1f}% coverage",
]

axes[1, 1].text(0.1, 0.9, '\n'.join(summary_text), transform=axes[1, 1].transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()
output_png = os.path.join(RESULTS_DIR, 'step4_selection_visualization.png')
plt.savefig(output_png, dpi=150)
print(f"✓ Saved: {output_png}")
plt.close()

# ================================
# Summary
# ================================

print("\n" + "="*80)
print("STEP 4 COMPLETE")
print("="*80)
print(f"✓ Commercial catalysts analyzed:  {len(df_commercial)}")
print(f"✓ Catalysts selected:             {len(df_selected)}")
print(f"✓ Clusters covered:                {df_selected['cluster_id'].nunique()}/{df_commercial['cluster_id'].nunique()}")
print(f"\nSelected catalyst performance:")
print(f"  Mean ee:   {df_selected['predicted_ee'].mean():.2f}%")
print(f"  Median ee: {df_selected['predicted_ee'].median():.2f}%")
print(f"  Range:     {df_selected['predicted_ee'].min():.2f}% - {df_selected['predicted_ee'].max():.2f}%")
print(f"\nSelection breakdown:")
print(f"  From Top 10:          {(df_selected['commercial_rank'] <= 10).sum()}")
print(f"  Best in cluster only: {(df_selected['commercial_rank'] > 10).sum()}")
print(f"\nOutputs:")
print(f"  1. {output_commercial}")
print(f"  2. {output_selected}")
print(f"  3. {output_cluster}")
print(f"  4. {output_excel}")
print(f"  5. {output_report}")
print(f"  6. {output_png}")
print(f"\n✅ Ready for experimental validation!")
print("="*80 + "\n")
