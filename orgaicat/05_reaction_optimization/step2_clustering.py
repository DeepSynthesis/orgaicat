#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 2: Hierarchical Clustering of Catalyst Library

This script:
1. Loads UMAP coordinates (2D) from Step 1
2. Evaluates optimal number of clusters using composite score (multi-criteria)
3. Performs hierarchical clustering (Ward linkage) on UMAP coordinates
4. Validates clustering quality

Selection Method:
- Uses weighted composite score combining:
  * Silhouette Score (40%): Cluster separation quality
  * Calinski-Harabasz (25%): Between/within cluster variance ratio
  * Davies-Bouldin (20%): Cluster similarity (inverted)
  * Elbow Method (15%): Diminishing returns in inertia

Input files (from results/):
- step1_catalyst_library.csv: Catalyst library with UMAP coordinates

Output files (saved to results/):
- step2_clustering_metrics.csv: Metrics for different cluster numbers
- step2_optimal_clusters.txt: Recommended optimal number of clusters
- step2_catalyst_clusters.csv: Catalysts with cluster assignments
- step2_cluster_summary.csv: Cluster statistics
- step2_metrics_evaluation.png: Visualization of clustering metrics
- step2_clustering_result.png: Final clustering visualization
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# ================================
# Configuration
# ================================

RESULTS_DIR = 'results'
INPUT_CSV = os.path.join(RESULTS_DIR, 'step1_catalyst_library.csv')

# Clustering parameters
CLUSTER_RANGE = range(5, 31)  # Test 5 to 30 clusters
LINKAGE_METHOD = 'ward'

# Metric weights for composite score (from original analysis)
WEIGHT_SILHOUETTE = 0.40  # Most important: measures separation quality
WEIGHT_CALINSKI = 0.25    # Second: variance ratio
WEIGHT_DAVIES = 0.20      # Third: cluster similarity
WEIGHT_ELBOW = 0.15       # Fourth: diminishing returns

# Override: Set to a specific value to use that number instead of auto-optimization
# Set to None to use automatic composite score optimization
# After removing non-amine catalyst, analysis shows:
#   - n=20: First local maximum (score=0.857, sil=0.581)
#   - n=24: Second local maximum (score=0.935, sil=0.589) ⭐ BEST
#   - n=29: Global maximum (score=0.937, sil=0.582)
# We choose n=24 as it represents the best balance between clustering quality
# and avoiding over-segmentation.
OVERRIDE_N_CLUSTERS = 23  # Second stable local maximum with excellent metrics

# ================================
# Load Data
# ================================

print("\n" + "="*80)
print("STEP 2.1: LOADING CATALYST DATA")
print("="*80)

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"Input file not found: {INPUT_CSV}\nPlease run step1_featurization.py first.")

df_catalysts = pd.read_csv(INPUT_CSV)

print(f"✓ Loaded catalyst library: {len(df_catalysts)} catalysts")

if 'UMAP_1' not in df_catalysts.columns or 'UMAP_2' not in df_catalysts.columns:
    raise ValueError("UMAP coordinates not found in input file.")

X_umap = df_catalysts[['UMAP_1', 'UMAP_2']].values
print(f"✓ Extracted UMAP coordinates: {X_umap.shape}")

print(f"\nNote: Clustering will be performed on {X_umap.shape[1]}D UMAP coordinates")
print(f"      Optimal cluster number will be determined using composite score")

# ================================
# Step 2.2: Compute Linkage Matrix
# ================================

print("\n" + "="*80)
print("STEP 2.2: COMPUTING HIERARCHICAL LINKAGE")
print("="*80)

print(f"\nComputing Ward linkage matrix on {X_umap.shape[1]}D UMAP coordinates...")
linkage_matrix = linkage(X_umap, method=LINKAGE_METHOD, metric='euclidean')
print(f"✓ Linkage matrix computed: shape {linkage_matrix.shape}")

# ================================
# Step 2.3: Evaluate Optimal Number of Clusters
# ================================

print("\n" + "="*80)
print("STEP 2.3: EVALUATING OPTIMAL NUMBER OF CLUSTERS")
print("="*80)

print(f"\nTesting cluster numbers from {min(CLUSTER_RANGE)} to {max(CLUSTER_RANGE)}...")
print("Computing metrics: Silhouette, Calinski-Harabasz, Davies-Bouldin, Elbow\n")

metrics_results = {
    'n_clusters': [],
    'inertia': [],
    'silhouette': [],
    'calinski_harabasz': [],
    'davies_bouldin': []
}

for n_clusters in CLUSTER_RANGE:
    # Get cluster assignments
    labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

    # Metric 1: Inertia (within-cluster sum of squares)
    inertia = 0
    for cluster_id in range(1, n_clusters + 1):
        cluster_points = X_umap[labels == cluster_id]
        if len(cluster_points) > 0:
            centroid = cluster_points.mean(axis=0)
            inertia += ((cluster_points - centroid) ** 2).sum()

    # Metric 2: Silhouette Score
    sil_score = silhouette_score(X_umap, labels)

    # Metric 3: Calinski-Harabasz Index
    ch_score = calinski_harabasz_score(X_umap, labels)

    # Metric 4: Davies-Bouldin Index
    db_score = davies_bouldin_score(X_umap, labels)

    # Store results
    metrics_results['n_clusters'].append(n_clusters)
    metrics_results['inertia'].append(inertia)
    metrics_results['silhouette'].append(sil_score)
    metrics_results['calinski_harabasz'].append(ch_score)
    metrics_results['davies_bouldin'].append(db_score)

    # Progress indicator
    if n_clusters % 5 == 0:
        print(f"n={n_clusters:2d}: Sil={sil_score:.4f}, CH={ch_score:.1f}, DB={db_score:.3f}")

df_metrics = pd.DataFrame(metrics_results)

# ================================
# Step 2.4: Compute Composite Score
# ================================

print("\n" + "="*80)
print("STEP 2.4: COMPUTING COMPOSITE SCORE")
print("="*80)

print(f"\nNormalizing metrics and computing composite score...")
print(f"Weights:")
print(f"  Silhouette:        {WEIGHT_SILHOUETTE:.0%}")
print(f"  Calinski-Harabasz: {WEIGHT_CALINSKI:.0%}")
print(f"  Davies-Bouldin:    {WEIGHT_DAVIES:.0%}")
print(f"  Elbow Method:      {WEIGHT_ELBOW:.0%}")

# Normalize metrics to [0, 1]
sil_norm = (df_metrics['silhouette'] - df_metrics['silhouette'].min()) / \
           (df_metrics['silhouette'].max() - df_metrics['silhouette'].min())

ch_norm = (df_metrics['calinski_harabasz'] - df_metrics['calinski_harabasz'].min()) / \
          (df_metrics['calinski_harabasz'].max() - df_metrics['calinski_harabasz'].min())

# Davies-Bouldin: LOWER is better, so invert
db_norm = 1 - (df_metrics['davies_bouldin'] - df_metrics['davies_bouldin'].min()) / \
              (df_metrics['davies_bouldin'].max() - df_metrics['davies_bouldin'].min())

# Elbow: second derivative of inertia
inertias = df_metrics['inertia'].values
inertia_diff = -np.diff(inertias)  # Negative because inertia decreases
inertia_diff2 = np.diff(inertia_diff)

# Pad to match length
elbow_scores = np.zeros(len(df_metrics))
elbow_scores[2:] = inertia_diff2
elbow_norm = (elbow_scores - elbow_scores.min()) / (elbow_scores.max() - elbow_scores.min() + 1e-10)

# Compute weighted composite score
composite_score = (
    WEIGHT_SILHOUETTE * sil_norm +
    WEIGHT_CALINSKI * ch_norm +
    WEIGHT_DAVIES * db_norm +
    WEIGHT_ELBOW * elbow_norm
)

df_metrics['composite_score'] = composite_score

# Find optimal

if OVERRIDE_N_CLUSTERS is not None:
    # Use override value
    best_n = OVERRIDE_N_CLUSTERS
    best_idx = df_metrics[df_metrics["n_clusters"] == best_n].index[0]
    best_score = df_metrics.loc[best_idx, "composite_score"]
    best_silhouette = df_metrics.loc[best_idx, "silhouette"]

    auto_best_idx = df_metrics["composite_score"].idxmax()
    auto_best_n = int(df_metrics.loc[auto_best_idx, "n_clusters"])
    auto_best_score = df_metrics["composite_score"].max()

    print(f"\n⚠️  Using OVERRIDE value: n={best_n}")
    print(f"   (Auto-optimization suggests n={auto_best_n}, score={auto_best_score:.4f})")
else:
    # Use automatic optimization
    best_idx = df_metrics["composite_score"].idxmax()
    best_n = int(df_metrics.loc[best_idx, "n_clusters"])
    best_score = df_metrics.loc[best_idx, "composite_score"]
    best_silhouette = df_metrics.loc[best_idx, "silhouette"]

print(f"\n{'='*80}")
print(f"OPTIMAL NUMBER OF CLUSTERS: {best_n}")
print(f"{'='*80}")
print(f"  Composite Score: {best_score:.4f}")
print(f"  Silhouette:      {best_silhouette:.4f}")
print(f"\n  Individual metrics for n={best_n}:")
print(f"    Silhouette:        {df_metrics.loc[best_idx, 'silhouette']:.4f}")
print(f"    Calinski-Harabasz: {df_metrics.loc[best_idx, 'calinski_harabasz']:.1f}")
print(f"    Davies-Bouldin:    {df_metrics.loc[best_idx, 'davies_bouldin']:.4f}")

# Show top 5 candidates
print(f"\n  Top 5 candidates by composite score:")
top5 = df_metrics.nlargest(5, 'composite_score')[['n_clusters', 'composite_score', 'silhouette']]
for idx, row in top5.iterrows():
    print(f"    n={int(row['n_clusters']):2d}: composite={row['composite_score']:.4f}, sil={row['silhouette']:.4f}")

# Save metrics
metrics_file = os.path.join(RESULTS_DIR, 'step2_clustering_metrics.csv')
df_metrics.to_csv(metrics_file, index=False)
print(f"\n✓ Saved: {metrics_file}")

# Save optimal value
optimal_file = os.path.join(RESULTS_DIR, 'step2_optimal_clusters.txt')
with open(optimal_file, 'w') as f:
    f.write(f"{best_n}\n")
print(f"✓ Saved: {optimal_file}")

# ================================
# Step 2.5: Final Clustering
# ================================

print("\n" + "="*80)
print(f"STEP 2.5: PERFORMING FINAL CLUSTERING (n={best_n})")
print("="*80)

# Perform final clustering
final_labels = fcluster(linkage_matrix, best_n, criterion='maxclust')

# Calculate final metrics on UMAP coordinates
final_silhouette = silhouette_score(X_umap, final_labels)
final_ch = calinski_harabasz_score(X_umap, final_labels)
final_db = davies_bouldin_score(X_umap, final_labels)

print(f"\nFinal clustering quality metrics:")
print(f"  Silhouette Score:      {final_silhouette:.4f} (Excellent if > 0.5)")
print(f"  Calinski-Harabasz:     {final_ch:.1f} (Higher is better)")
print(f"  Davies-Bouldin:        {final_db:.3f} (Lower is better)")

# Add cluster assignments to DataFrame
df_catalysts['cluster_id'] = final_labels

# Cluster statistics
cluster_counts = pd.Series(final_labels).value_counts().sort_index()
print(f"\nCluster size statistics:")
print(f"  Total clusters: {best_n}")
print(f"  Smallest:       {cluster_counts.min()}")
print(f"  Largest:        {cluster_counts.max()}")
print(f"  Mean:           {cluster_counts.mean():.1f} ± {cluster_counts.std():.1f}")

# ================================
# Step 2.6: Visualize Metrics
# ================================

print("\n" + "="*80)
print("STEP 2.6: VISUALIZING CLUSTERING METRICS")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Composite Score
axes[0, 0].plot(df_metrics['n_clusters'], df_metrics['composite_score'],
               marker='o', linewidth=2.5, markersize=7, color='darkblue', alpha=0.7)
axes[0, 0].scatter(best_n, best_score,
                  s=400, color='red', marker='*', edgecolors='darkred',
                  linewidths=2, zorder=10, label=f'Optimal: n={best_n}')
axes[0, 0].axvline(x=best_n, color='red', linestyle='--', alpha=0.5, linewidth=2)
axes[0, 0].set_xlabel('Number of Clusters', fontsize=11)
axes[0, 0].set_ylabel('Composite Score', fontsize=11)
axes[0, 0].set_title('Composite Score (Multi-Criteria)', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Silhouette Score
axes[0, 1].plot(df_metrics['n_clusters'], df_metrics['silhouette'],
               marker='s', linewidth=2, markersize=6, color='forestgreen')
axes[0, 1].axvline(x=best_n, color='red', linestyle='--', alpha=0.5, linewidth=2)
axes[0, 1].set_xlabel('Number of Clusters', fontsize=11)
axes[0, 1].set_ylabel('Silhouette Score', fontsize=11)
axes[0, 1].set_title('Silhouette Score (Higher is Better)', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Plot 3: Calinski-Harabasz
axes[1, 0].plot(df_metrics['n_clusters'], df_metrics['calinski_harabasz'],
               marker='^', linewidth=2, markersize=6, color='darkorange')
axes[1, 0].axvline(x=best_n, color='red', linestyle='--', alpha=0.5, linewidth=2)
axes[1, 0].set_xlabel('Number of Clusters', fontsize=11)
axes[1, 0].set_ylabel('Calinski-Harabasz Index', fontsize=11)
axes[1, 0].set_title('Calinski-Harabasz Score (Higher is Better)', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3)

# Plot 4: Elbow Method
axes[1, 1].plot(df_metrics['n_clusters'], df_metrics['inertia'],
               marker='D', linewidth=2, markersize=6, color='steelblue')
axes[1, 1].axvline(x=best_n, color='red', linestyle='--', alpha=0.5, linewidth=2)
axes[1, 1].set_xlabel('Number of Clusters', fontsize=11)
axes[1, 1].set_ylabel('Inertia', fontsize=11)
axes[1, 1].set_title('Elbow Method', fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
metrics_png = os.path.join(RESULTS_DIR, 'step2_metrics_evaluation.png')
plt.savefig(metrics_png, dpi=150)
print(f"✓ Saved: {metrics_png}")
plt.close()

# ================================
# Step 2.7: Visualize Clustering
# ================================

print("\n" + "="*80)
print("STEP 2.7: VISUALIZING CLUSTERING RESULT")
print("="*80)

# Choose colormap
cmap = 'tab10' if best_n <= 10 else ('tab20' if best_n <= 20 else 'viridis')

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Left: UMAP with clusters
scatter = axes[0].scatter(
    df_catalysts['UMAP_1'],
    df_catalysts['UMAP_2'],
    c=df_catalysts['cluster_id'],
    cmap=cmap,
    s=40,
    alpha=0.7,
    edgecolors='black',
    linewidths=0.5
)

# Add cluster centroids and labels
for cluster_id in range(1, best_n + 1):
    cluster_data = df_catalysts[df_catalysts['cluster_id'] == cluster_id]
    if len(cluster_data) > 0:
        cx = cluster_data['UMAP_1'].mean()
        cy = cluster_data['UMAP_2'].mean()

        # Draw centroid marker
        axes[0].scatter(cx, cy, marker='X', s=300,
                       edgecolors='red', linewidths=2.5,
                       facecolors='none', zorder=10)

        # Add cluster ID label
        axes[0].text(cx, cy, str(cluster_id),
                    fontsize=10, fontweight='bold',
                    ha='center', va='center',
                    color='darkred', zorder=11)

plt.colorbar(scatter, ax=axes[0], label='Cluster ID')
axes[0].set_xlabel('UMAP Dimension 1', fontsize=12)
axes[0].set_ylabel('UMAP Dimension 2', fontsize=12)
axes[0].set_title(f'Hierarchical Clustering (n={best_n})\nSilhouette Score: {final_silhouette:.4f}',
                 fontsize=13, fontweight='bold')
axes[0].grid(alpha=0.3, linestyle='--')

# Right: Cluster size distribution
axes[1].bar(range(1, best_n + 1), cluster_counts.values,
           color='steelblue', edgecolor='black', alpha=0.7)
axes[1].axhline(y=cluster_counts.mean(), color='red', linestyle='--',
               linewidth=2, label=f'Mean: {cluster_counts.mean():.1f}')
axes[1].set_xlabel('Cluster ID', fontsize=12)
axes[1].set_ylabel('Number of Catalysts', fontsize=12)
axes[1].set_title('Cluster Size Distribution', fontsize=13, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
clustering_png = os.path.join(RESULTS_DIR, 'step2_clustering_result.png')
plt.savefig(clustering_png, dpi=150)
print(f"✓ Saved: {clustering_png}")
plt.close()

# ================================
# Step 2.8: Save Results
# ================================

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save catalyst library with cluster assignments
output_csv = os.path.join(RESULTS_DIR, 'step2_catalyst_clusters.csv')
df_catalysts.to_csv(output_csv, index=False)
print(f"✓ Saved: {output_csv}")

# Save cluster summary
cluster_summary = df_catalysts.groupby('cluster_id').agg({
    'cat_id': 'count',
    'UMAP_1': ['mean', 'std'],
    'UMAP_2': ['mean', 'std']
}).round(3)
cluster_summary.columns = ['Size', 'UMAP1_mean', 'UMAP1_std', 'UMAP2_mean', 'UMAP2_std']

summary_csv = os.path.join(RESULTS_DIR, 'step2_cluster_summary.csv')
cluster_summary.to_csv(summary_csv)
print(f"✓ Saved: {summary_csv}")

# ================================
# Summary
# ================================

print("\n" + "="*80)
print("STEP 2 COMPLETE")
print("="*80)
print(f"✓ Catalysts clustered:  {len(df_catalysts)}")
print(f"✓ Number of clusters:   {best_n} (composite score optimized)")
print(f"✓ Silhouette Score:     {final_silhouette:.4f}")
print(f"\nOutputs:")
print(f"  1. {metrics_file}")
print(f"  2. {optimal_file}")
print(f"  3. {output_csv}")
print(f"  4. {summary_csv}")
print(f"  5. {metrics_png}")
print(f"  6. {clustering_png}")
print(f"\nNext: Run step3_forward_prediction.py")
print("="*80 + "\n")
