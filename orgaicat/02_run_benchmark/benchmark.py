#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ML Benchmarking Framework

Systematically evaluates multiple ML models across different descriptors using
multi-core parallelization.

Features:
- Batch testing of all descriptor CSV files
- Multi-core CPU parallelization
- Resume functionality for interrupted runs
- Structured output with aggregated summary

Usage:
    # New run
    python benchmark.py --processes 4

    # Resume interrupted run
    python benchmark.py --processes 4 --resume_dir benchmark_results/benchmark_...

    # Test mode (quick validation)
    python benchmark.py --test_mode
"""

import os
import argparse
import time
import logging
import numpy as np
import pandas as pd
import json
import shutil
from datetime import datetime
import matplotlib.pyplot as plt
from itertools import product
from multiprocessing import Pool, current_process
import importlib

# --- GLOBAL CONFIGURATION ---
# Json Encoder for saving numpy types
class NumpyEncoder(json.JSONEncoder):
    """Convert NumPy types to JSON serializable types"""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

# --- UTILITY FUNCTIONS ---
def ee2deltaG_np(ee_array, T_array):
    """Numpy version for CPU calculations."""
    R = 8.314
    ee_array = np.clip(ee_array, None, 99.9999)
    T_array_kelvin = np.array(T_array) + 273.15
    # Avoid division by zero for ee=100
    ratioRS_array = (100 + ee_array) / (100 - ee_array)
    deltaG_array = -np.log(ratioRS_array) * R * T_array_kelvin / (1000 * 4.184)
    return deltaG_array

# --- DATA PREPROCESSING ---
def preprocess_data_cpu(data_path, is_test_mode=False):
    """Load and preprocess data from CSV file on the CPU using pandas."""
    df = pd.read_csv(data_path)
    
    if is_test_mode:
        print(f"--- TEST MODE: Using only the first 200 samples from {os.path.basename(data_path)} ---")
        df = df.head(200)

    df["p1_ee"] = pd.to_numeric(df["p1_ee"], errors='coerce')
    df.dropna(subset=['p1_ee'], inplace=True)

    p1_ee_abs = np.abs(df['p1_ee'].values)
    p1_ee_abs = np.clip(p1_ee_abs, 0, 99.9)
    temperature = df['temperature'].values
    
    p1_deltaG_abs = ee2deltaG_np(p1_ee_abs, temperature)

    # Define non-feature columns that should always be excluded
    non_feature_cols = [
        'p1_ee', 'temperature', 'cat_1_canonical_smiles', 
        'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles', 
        'product_1_canonical_smiles', 's12_a12_smiles'
    ]
    # Filter out non-feature columns that are actually present in the dataframe
    feature_cols = [col for col in df.columns if col not in non_feature_cols]
    X = df[feature_cols].copy()
    
    missing_values = X.isnull().sum().sum()
    if missing_values > 0:
        X.fillna(0, inplace=True)
    
    return X, p1_deltaG_abs, temperature, p1_ee_abs

# --- CORE EXPERIMENT RUNNER ---
def run_single_experiment(args_tuple):
    """
    This function runs a single, complete K-Fold CV experiment for one model on one descriptor set.
    It's designed to be called by a multiprocessing Pool.
    """
    model_config, descriptor_path, settings = args_tuple
    
    # --- Worker-specific Imports and Setup ---
    from sklearn.model_selection import KFold
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # Dynamically import the model class within the worker
    try:
        module = importlib.import_module(model_config['module'])
        model_class = getattr(module, model_config['class_name'])
    except Exception as e:
        print(f"Failed to import {model_config['class_name']} from {model_config['module']}. Error: {e}")
        return False

    descriptor_name = os.path.splitext(os.path.basename(descriptor_path))[0]
    model_name = model_config['name']
    
    experiment_dir = os.path.join(settings.output_dir, descriptor_name, model_name)
    reports_dir = os.path.join(experiment_dir, "reports")
    plots_dir = os.path.join(experiment_dir, "plots")
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    log_file = os.path.join(experiment_dir, "run.log")
    logger = logging.getLogger(f"{descriptor_name}_{model_name}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(log_file)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    process_name = current_process().name
    logger.info(f"Worker '{process_name}' started for: Model='{model_name}', Descriptor='{descriptor_name}'")

    try:
        # --- STAGE 1: CPU PREPROCESSING ---
        logger.info(f"Loading data from {descriptor_path}")
        X_cpu, y_cpu, temp_cpu, ee_cpu = preprocess_data_cpu(descriptor_path, settings.test_mode)
        logger.info(f"Loaded {len(X_cpu)} samples.")

        # --- STAGE 2: K-FOLD CROSS-VALIDATION ---
        kf = KFold(n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state)
        
        fold_metrics = []
        out_of_fold_predictions = pd.DataFrame()

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_cpu)):
            logger.info(f"--- Starting Fold {fold + 1}/{settings.cv_folds} ---")
            
            X_train_cpu, X_val_cpu = X_cpu.iloc[train_idx], X_cpu.iloc[val_idx]
            y_train_cpu, y_val_cpu = y_cpu[train_idx], y_cpu[val_idx]
            temp_val_cpu = temp_cpu[val_idx]
            ee_val_cpu = ee_cpu[val_idx]
            
            selector = VarianceThreshold(threshold=0.0)
            selector.fit(X_train_cpu)
            cols_to_keep = X_train_cpu.columns[selector.get_support()]
            X_train_cpu = X_train_cpu[cols_to_keep]
            X_val_cpu = X_val_cpu[cols_to_keep]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_cpu)
            X_val_scaled = scaler.transform(X_val_cpu)
            y_train_final = y_train_cpu
            y_val_final = y_val_cpu

            logger.info(f"Training model '{model_name}'...")
            params = model_config.get('params', {})
            model = model_class(**params)
            model.fit(X_train_scaled, y_train_final)
            
            logger.info("Evaluating model on validation set...")
            y_pred_deltaG_raw = model.predict(X_val_scaled)
            
            mse_deltaG = mean_squared_error(y_val_final, y_pred_deltaG_raw)
            
            R = 8.314
            T_array_kelvin = np.array(temp_val_cpu) + 273.15
            ratioRS_array = np.exp(-y_pred_deltaG_raw * 1000 * 4.184 / (R * T_array_kelvin))
            ee_pred_np_raw = 100 * (ratioRS_array - 1) / (ratioRS_array + 1)
            
            ee_pred_clipped = np.clip(ee_pred_np_raw, 0, 99.9)
            mse_ee = mean_squared_error(ee_val_cpu, ee_pred_clipped)

            fold_results = {
                'fold': fold + 1,
                'deltaG_rmse': np.sqrt(mse_deltaG),
                'deltaG_mae': mean_absolute_error(y_val_final, y_pred_deltaG_raw),
                'deltaG_r2': r2_score(y_val_final, y_pred_deltaG_raw),
                'ee_rmse': np.sqrt(mse_ee),
                'ee_mae': mean_absolute_error(ee_val_cpu, ee_pred_clipped),
                'ee_r2': r2_score(ee_val_cpu, ee_pred_clipped)
            }
            
            fold_metrics.append(fold_results)
            logger.info(f"Fold {fold + 1} Metrics: {fold_results}")
            
            fold_preds_df = pd.DataFrame({
                'index': X_val_cpu.index,
                'true_deltaG': y_val_final,
                'predicted_deltaG': y_pred_deltaG_raw,
                'true_ee': ee_val_cpu,
                'predicted_ee': ee_pred_clipped
            })
            out_of_fold_predictions = pd.concat([out_of_fold_predictions, fold_preds_df])

        logger.info("Aggregating and saving results for this experiment.")
        metrics_df = pd.DataFrame(fold_metrics)
        aggregated_metrics = metrics_df.drop(columns='fold').agg(['mean', 'std'])
        
        metrics_df.to_csv(os.path.join(reports_dir, "per_fold_metrics.csv"), index=False)
        aggregated_metrics.to_csv(os.path.join(reports_dir, "final_evaluation_metrics.csv"))
        
        oof_preds = out_of_fold_predictions.sort_values('index')
        oof_preds.to_csv(os.path.join(reports_dir, "out_of_fold_predictions.csv"), index=False)

        plt.figure(figsize=(8, 8))
        plt.scatter(oof_preds['true_ee'], oof_preds['predicted_ee'], alpha=0.6, edgecolors='k', s=50)
        plt.plot([0, 100], [0, 100], 'r--', lw=2, label='Ideal')
        plt.xlabel('True ee (%)', fontsize=12)
        plt.ylabel('Predicted ee (%)', fontsize=12)
        final_r2 = aggregated_metrics.loc['mean', 'ee_r2']
        plt.title(f'OOF True vs. Predicted ee ({model_name} on {descriptor_name})\nMean R² = {final_r2:.3f}', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xlim(0, 100)
        plt.ylim(0, 100)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "out_of_fold_scatter_plot.png"), dpi=300)
        plt.close()

        logger.info(f"Experiment finished successfully for Model='{model_name}', Descriptor='{descriptor_name}'")
        return True

    except Exception as e:
        logger.error(f"An error occurred in experiment: Model='{model_name}', Descriptor='{descriptor_name}'", exc_info=True)
        return False

# --- MAIN ORCHESTRATOR ---
def main(settings):
    """Main execution pipeline to set up and launch parallel experiments."""
    
    # --- Setup Output Directory ---
    if settings.resume_dir:
        if not os.path.isdir(settings.resume_dir):
            print(f"Error: Resume directory not found at '{settings.resume_dir}'")
            return
        settings.output_dir = settings.resume_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        settings.output_dir = os.path.join('benchmark_results', f"benchmark_{timestamp}")
        os.makedirs(settings.output_dir, exist_ok=True)

    # --- Setup Logging ---
    log_file = os.path.join(settings.output_dir, "_main_orchestrator.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        force=True
    )
    logger = logging.getLogger("MAIN")
    
    if settings.resume_dir:
        logger.info(f"--- RESUMING RUN in directory: {settings.output_dir} ---")
    else:
        logger.info("--- STARTING NEW BATCH ML BENCHMARKING RUN ---")
        repro_dir = os.path.join(settings.output_dir, "_reproducibility")
        os.makedirs(repro_dir, exist_ok=True)
        with open(os.path.join(repro_dir, 'settings.json'), 'w') as f:
            json.dump(vars(settings), f, indent=4, cls=NumpyEncoder)
        shutil.copy2(__file__, os.path.join(repro_dir, 'script_copy.py'))

    # --- Discover Descriptor Files ---
    logger.info(f"Scanning for descriptor files in: {settings.data_dir}")
    try:
        descriptor_files = [os.path.join(settings.data_dir, f) for f in os.listdir(settings.data_dir) if f.endswith('.csv')]
        if not descriptor_files:
            logger.error(f"No CSV files found in {settings.data_dir}. Exiting.")
            return
        logger.info(f"Found {len(descriptor_files)} descriptor files to test.")
    except FileNotFoundError:
        logger.error(f"Data directory not found: {settings.data_dir}. Exiting.")
        return

    # --- Define Model Zoo ---
    logger.info("Defining the model zoo for benchmarking...")
    MODELS_TO_TEST = [
        {'name': 'sklearn_Lasso', 'module': 'sklearn.linear_model', 'class_name': 'Lasso', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_ElasticNet', 'module': 'sklearn.linear_model', 'class_name': 'ElasticNet', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_KNeighbors', 'module': 'sklearn.neighbors', 'class_name': 'KNeighborsRegressor', 'params': {}},
        {'name': 'sklearn_DecisionTree', 'module': 'sklearn.tree', 'class_name': 'DecisionTreeRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_SVR', 'module': 'sklearn.svm', 'class_name': 'SVR', 'params': {}},
        {'name': 'sklearn_RandomForest', 'module': 'sklearn.ensemble', 'class_name': 'RandomForestRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_GradientBoosting', 'module': 'sklearn.ensemble', 'class_name': 'GradientBoostingRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_ExtraTrees', 'module': 'sklearn.ensemble', 'class_name': 'ExtraTreesRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_AdaBoost', 'module': 'sklearn.ensemble', 'class_name': 'AdaBoostRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'sklearn_MLP', 'module': 'sklearn.neural_network', 'class_name': 'MLPRegressor', 'params': {'hidden_layer_sizes': (300, 300), 'random_state': settings.random_state, 'max_iter': 500}},
        {'name': 'XGBoost_CPU', 'module': 'xgboost', 'class_name': 'XGBRegressor', 'params': {'random_state': settings.random_state}},
        {'name': 'LightGBM_CPU', 'module': 'lightgbm', 'class_name': 'LGBMRegressor', 'params': {'random_state': settings.random_state, 'verbose': -1}},
    ]
    logger.info(f"Defined {len(MODELS_TO_TEST)} models to test.")
    
    # --- Create Task Queue, skipping completed experiments if resuming ---
    tasks = []
    logger.info("Checking for completed experiments to skip...")
    for (descriptor_path, model_config) in product(descriptor_files, MODELS_TO_TEST):
        descriptor_name = os.path.splitext(os.path.basename(descriptor_path))[0]
        model_name = model_config['name']
        
        metric_path = os.path.join(settings.output_dir, descriptor_name, model_name, "reports", "final_evaluation_metrics.csv")
        
        if settings.resume_dir and os.path.exists(metric_path):
            logger.info(f"Skipping completed experiment: {descriptor_name} / {model_name}")
            continue
            
        tasks.append((model_config, descriptor_path, settings))
    
    if not tasks:
        logger.info("All experiments were already completed. Nothing to do.")
    else:
        logger.info(f"Found {len(tasks)} incomplete or new experiments to run.")
        start_time = time.time()
        logger.info(f"Starting parallel execution on {settings.processes} processes...")
        
        with Pool(processes=settings.processes) as pool:
            results = pool.map(run_single_experiment, tasks)
        
        end_time = time.time()
        logger.info(f"--- All experiments completed in {(end_time - start_time) / 60:.2f} minutes ---")
        
        successful_runs = sum(results)
        failed_runs = len(results) - successful_runs
        logger.info(f"Run summary: {successful_runs} successful, {failed_runs} failed.")

    # --- Final Aggregation ---
    logger.info("Aggregating results from all experiments into a final summary file...")
    summary_data = []
    
    formatting_rules = {
        'deltaG_r2': 3, 'deltaG_rmse': 3, 'deltaG_mae': 3,
        'ee_r2': 3, 'ee_rmse': 2, 'ee_mae': 2
    }
    final_column_order = [
        'descriptor', 'model',
        'deltaG_r2', 'deltaG_rmse', 'deltaG_mae',
        'ee_r2', 'ee_rmse', 'ee_mae'
    ]
    
    for descriptor_file in descriptor_files:
        descriptor_name = os.path.splitext(os.path.basename(descriptor_file))[0]
        for model_config in MODELS_TO_TEST:
            model_name = model_config['name']
            metric_path = os.path.join(settings.output_dir, descriptor_name, model_name, "reports", "final_evaluation_metrics.csv")
            
            row = {'descriptor': descriptor_name, 'model': model_name}
            if os.path.exists(metric_path):
                try:
                    df = pd.read_csv(metric_path, index_col=0)
                    for col, decimals in formatting_rules.items():
                        mean_val = df.loc['mean', col]
                        std_val = df.loc['std', col]
                        row[col] = f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"
                except Exception:
                    for col in formatting_rules:
                        row[col] = "Error Reading"
            else:
                for col in formatting_rules:
                    row[col] = "NA (Failed)"
            summary_data.append(row)
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df[final_column_order]
        summary_path = os.path.join(settings.output_dir, "_SUMMARY_all_results.csv")
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"Final summary report saved to: {summary_path}")
    else:
        logger.warning("No metric files were found to create a final summary.")

    logger.info("--- BENCHMARKING RUN COMPLETE ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced, CPU-based parallelized ML model benchmarking framework.")
    
    parser.add_argument('--data_dir', type=str, default="../descriptors", help='Directory containing the input descriptor CSV files.')
    parser.add_argument('--base_output_dir', type=str, default='benchmark_results', help='Base directory for new benchmark runs.')
    parser.add_argument('--resume_dir', type=str, default=None, help='Path to an existing benchmark directory to resume a failed run.')
    
    parser.add_argument('--cv_folds', type=int, default=10, help='Number of cross-validation folds.')
    parser.add_argument('--random_state', type=int, default=42, help='Global random seed for reproducibility.')
    parser.add_argument('--processes', type=int, default=4, help='Number of parallel processes to use for running experiments.')
    parser.add_argument('--test_mode', action='store_true', help='If set, runs in test mode on a small subset of data (200 samples).')

    args = parser.parse_args()
    
    main(args)
