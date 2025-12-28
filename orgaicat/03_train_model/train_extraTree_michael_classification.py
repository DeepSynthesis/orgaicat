#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ExtraTrees classifier with nested cross-validation for ee% tiers.

Workflow:
1. Categorize ee% into four tiers (Low, Moderate, Good, Excellent)
2. Train ExtraTreesClassifier using nested CV with Bayesian optimization
3. Cache trained models for efficient re-runs
4. Generate ROC curves and classification metrics

Usage:
python sklearn_opt_extraTree_michael_classification.py
python sklearn_opt_extraTree_michael_classification.py --input_file "path/to/data.csv"
"""

import os
import logging
import numpy as np
import pandas as pd
import json
import shutil
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Sklearn components
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, roc_curve, auc, classification_report
from sklearn.feature_selection import VarianceThreshold

# Skopt for Bayesian Optimization
from skopt import gp_minimize
from skopt.space import Integer, Categorical
from skopt.utils import use_named_args

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)

# Classification tier definitions
CLASS_NAMES = ['Low (<30%)', 'Moderate (30-60%)', 'Good (60-90%)', 'Excellent (>=90%)']
CLASS_BINS = [0, 30, 60, 90, 101]
CLASS_LABELS = [0, 1, 2, 3]

# Utility functions
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        elif isinstance(obj, np.floating): return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        elif isinstance(obj, np.bool_): return bool(obj)
        return super(NumpyEncoder, self).default(obj)

# Data processing functions
def preprocess_and_classify_data(data_path, num_test_rows=None):
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    if num_test_rows:
        logger.warning(f"TEST MODE: Using only the first {num_test_rows} rows.")
        df = df.head(num_test_rows)
    
    df["p1_ee"] = pd.to_numeric(df["p1_ee"], errors='coerce')
    df.dropna(subset=['p1_ee'], inplace=True)
    
    p1_ee_abs = np.abs(df['p1_ee'])
    
    y_class = pd.cut(p1_ee_abs, bins=CLASS_BINS, labels=CLASS_LABELS, right=False, include_lowest=True)
    y_class = y_class.astype(int)
    logger.info(f"Target distribution:\n{y_class.value_counts().sort_index()}")

    non_feature_cols = ['p1_ee', 'cat_1_canonical_smiles', 'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles', 'product_1_canonical_smiles', 's12_a12_smiles']
    feature_cols = [col for col in df.columns if col not in non_feature_cols]
    X = df[feature_cols].copy()
    
    return X, y_class

# Core modeling and optimization

param_space = [
    Integer(50, 1200, name='n_estimators'),
    Integer(5, 50, name='max_depth'),
    Integer(2, 20, name='min_samples_split'),
    Integer(1, 20, name='min_samples_leaf'),
    Categorical(['sqrt', 'log2', 0.5, 0.7], name='max_features'),
    Categorical(['gini', 'entropy'], name='criterion'),
]
param_names = [p.name for p in param_space]


def run_nested_cv(settings):
    num_rows = 500 if settings.test_mode else None
    X_df, y_class = preprocess_and_classify_data(settings.input_file, num_test_rows=num_rows)
    
    outer_cv = KFold(n_splits=settings.outer_folds, shuffle=True, random_state=settings.random_state)
    
    all_y_true = []
    all_y_proba = []
    
    outer_loop_results = []
    start_fold = 0
    reports_dir = os.path.join(settings.output_dir, "reports")
    models_dir = os.path.join(settings.output_dir, "saved_models")
    os.makedirs(models_dir, exist_ok=True)

    progress_file = os.path.join(reports_dir, "outer_loop_progress.csv")
    if settings.resume_dir and os.path.exists(progress_file):
        progress_df = pd.read_csv(progress_file)
        outer_loop_results = progress_df.to_dict('records')
        start_fold = len(outer_loop_results)
        logger.info(f"Resuming from outer fold {start_fold + 1}. Loaded {start_fold} completed folds.")

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_df)):
        if fold_idx < start_fold:
            continue

        logger.info(f"\n{'='*25} Starting Outer Fold {fold_idx + 1}/{settings.outer_folds} {'='*25}")
        
        model_path = os.path.join(models_dir, f"fold_{fold_idx + 1}_classifier.joblib")
        
        X_train_outer_df, X_test_outer_df = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_train_outer, y_test_outer = y_class.iloc[train_idx], y_class.iloc[test_idx]

        best_params_for_fold = None

        if os.path.exists(model_path):
            logger.info(f"Loading pre-trained model for fold {fold_idx + 1}...")
            final_model, scaler, cols_to_keep, medians = joblib.load(model_path)
            
            params_report_path = os.path.join(reports_dir, f"fold_{fold_idx + 1}_best_params.json")
            if os.path.exists(params_report_path):
                with open(params_report_path, 'r') as f:
                    best_params_for_fold = json.load(f)

        else:
            logger.info(f"No pre-trained model found for fold {fold_idx + 1}. Starting optimization and training...")
            
            medians = X_train_outer_df.median()
            X_train_outer_df_filled = X_train_outer_df.fillna(medians)
            
            selector = VarianceThreshold(threshold=0.0).fit(X_train_outer_df_filled)
            cols_to_keep = X_train_outer_df.columns[selector.get_support()]
            X_train_outer_df_selected = X_train_outer_df_filled[cols_to_keep]
            
            scaler = StandardScaler()
            X_train_outer_scaled = scaler.fit_transform(X_train_outer_df_selected)
            
            @use_named_args(dimensions=param_space)
            def objective_function(**params):
                model = ExtraTreesClassifier(random_state=settings.random_state, n_jobs=-1, **params)
                inner_cv = KFold(n_splits=settings.inner_folds, shuffle=True, random_state=settings.random_state)
                auc_scores = cross_val_score(model, X_train_outer_scaled, y_train_outer,
                                             cv=inner_cv, scoring='roc_auc_ovr_weighted', n_jobs=1)
                return 1.0 - np.mean(auc_scores)

            logger.info(f"Starting Bayesian optimization with {settings.n_iter_inner} iterations...")
            search_result = gp_minimize(
                func=objective_function, dimensions=param_space,
                n_calls=settings.n_iter_inner, n_initial_points=settings.n_initial_points,
                random_state=settings.random_state + fold_idx, verbose=True
            )

            best_params_for_fold = {p.name: v for p, v in zip(param_space, search_result.x)}
            best_inner_cv_auc = 1.0 - search_result.fun
            logger.info(f"Optimization complete. Best CV ROC-AUC: {best_inner_cv_auc:.4f}")

            final_model = ExtraTreesClassifier(random_state=settings.random_state, n_jobs=-1, **best_params_for_fold)
            final_model.fit(X_train_outer_scaled, y_train_outer)
            
            joblib.dump((final_model, scaler, cols_to_keep, medians), model_path)
            logger.info(f"Model for fold {fold_idx + 1} saved to {model_path}")
            
            params_report_path = os.path.join(reports_dir, f"fold_{fold_idx + 1}_best_params.json")
            with open(params_report_path, 'w') as f:
                json.dump(best_params_for_fold, f, cls=NumpyEncoder, indent=4)

        X_test_outer_scaled = scaler.transform(X_test_outer_df.fillna(medians)[cols_to_keep])
        y_pred_proba = final_model.predict_proba(X_test_outer_scaled)
        
        all_y_true.append(y_test_outer)
        all_y_proba.append(y_pred_proba)

        fold_auc = roc_auc_score(y_test_outer, y_pred_proba, multi_class='ovr', average='weighted')
        
        if fold_idx >= len(outer_loop_results):
            fold_metrics = {
                'fold': fold_idx + 1,
                'weighted_roc_auc': fold_auc,
                'best_params': json.dumps(best_params_for_fold, cls=NumpyEncoder)
            }
            outer_loop_results.append(fold_metrics)
            pd.DataFrame(outer_loop_results).to_csv(progress_file, index=False)
        
        logger.info(f"Fold {fold_idx + 1} Weighted ROC-AUC: {fold_auc:.4f}. Progress saved.")

    final_results = {
        "summary_df": pd.DataFrame(outer_loop_results),
        "y_true": np.concatenate(all_y_true),
        "y_proba": np.concatenate(all_y_proba)
    }
    
    save_summary_and_plot_roc(final_results, settings)
    
    return final_results["summary_df"]


def save_summary_and_plot_roc(results, settings):
    reports_dir = os.path.join(settings.output_dir, "reports")
    plots_dir = os.path.join(settings.output_dir, "plots")
    
    logger.info("Nested Cross-Validation for Classification Finished")
    
    summary_df = results['summary_df']
    summary_stats = summary_df[['weighted_roc_auc']].agg(['mean', 'std'])
    logger.info("\nFinal Performance Summary:\n" + summary_stats.to_string())
    summary_stats.to_csv(os.path.join(reports_dir, "final_classification_summary.csv"))

    y_true = results['y_true']
    y_proba = results['y_proba']
    n_classes = len(CLASS_NAMES)
    
    lb = LabelBinarizer()
    y_true_binarized = lb.fit_transform(y_true)

    fpr, tpr, roc_auc = dict(), dict(), dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.style.use('default')
    _, ax = plt.subplots(figsize=(8, 7))
    
    colors = sns.color_palette("viridis", n_classes)
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=2.5,
                 label=f'{CLASS_NAMES[i]} (AUC = {roc_auc[i]:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.8)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    
    # Style harmonization
    ax.set_xlabel('False Positive Rate', fontsize=18)
    ax.set_ylabel('True Positive Rate', fontsize=18)
    ax.set_title('Multi-Class ROC Curve (One-vs-Rest)', fontsize=20)
    ax.legend(loc="lower right", fontsize=16)
    
    # Set tick parameters and sizes
    ax.tick_params(direction='in', top=True, right=True, labelsize=18)

    # Thicken the axis borders (spines)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    # Remove the grid
    ax.grid(False)
    
    plt.tight_layout()
    
    plot_path = os.path.join(plots_dir, "final_roc_curve.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    logger.info(f"ROC curve plot saved to: {plot_path}")
    
    y_pred = np.argmax(y_proba, axis=1)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    logger.info("\nOverall Classification Report:\n" + report)
    with open(os.path.join(reports_dir, "classification_report.txt"), "w") as f:
        f.write(report)


def main(settings):
    if settings.test_mode:
        settings.outer_folds, settings.inner_folds, settings.n_iter_inner, settings.n_initial_points = 2, 2, 5, 2
        
    repro_dir = os.path.join(settings.output_dir, "reproducibility")
    
    if not settings.resume_dir:
        for path in [settings.output_dir, repro_dir, os.path.join(settings.output_dir, "plots"), os.path.join(settings.output_dir, "reports")]:
            os.makedirs(path, exist_ok=True)
        with open(os.path.join(repro_dir, 'settings.json'), 'w') as f:
            json.dump(vars(settings), f, indent=4, cls=NumpyEncoder)
        shutil.copy2(__file__, os.path.join(repro_dir, 'script_copy.py'))

    log_file = os.path.join(repro_dir, "run.log")
    file_mode = 'a' if settings.resume_dir else 'w'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file, mode=file_mode), logging.StreamHandler()], force=True)
    
    logger.info("STARTING CLASSIFICATION NESTED CV RUN")
    
    run_nested_cv(settings)
    logger.info(f"Pipeline completed successfully! Results saved to: {settings.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-based ExtraTrees Classifier with Nested CV for ee% Tiers.")
    
    parser.add_argument('--input_file', type=str, default='../descriptors/michael_r_spoc_descriptors.csv', help='Path to the input CSV data file.')
    parser.add_argument('--base_output_dir', type=str, default='results/models_cpu_classification', help='Base directory to save model runs.')
    parser.add_argument('--resume_dir', type=str, default=None, help='Path to a previous run directory to resume.')
    parser.add_argument('--random_state', type=int, default=42, help='Seed for random operations.')
    parser.add_argument('--test_mode', action='store_true', help='Enable test mode for a quick pipeline verification run.')
    parser.add_argument('--outer_folds', type=int, default=10, help='Number of folds for the outer evaluation loop.')
    parser.add_argument('--inner_folds', type=int, default=5, help='Number of folds for the inner hyperparameter tuning CV.')
    parser.add_argument('--n_iter_inner', type=int, default=50, help='Number of optimization iterations for the inner loop.')
    parser.add_argument('--n_initial_points', type=int, default=10, help='Number of random initial points for Bayesian optimization.')

    args = parser.parse_args()

    if args.resume_dir:
        settings_path = os.path.join(args.resume_dir, 'reproducibility', 'settings.json')
        if not os.path.exists(settings_path):
            raise FileNotFoundError(f"Cannot resume: settings.json not found in {settings_path}")
        with open(settings_path, 'r') as f:
            loaded_settings_dict = json.load(f)
        settings = argparse.Namespace(**loaded_settings_dict)
        settings.output_dir = args.resume_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = os.path.join(args.base_output_dir, f"run_nested_classification_{timestamp}")
        settings = args

    main(settings)

