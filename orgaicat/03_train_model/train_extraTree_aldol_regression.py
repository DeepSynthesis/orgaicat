#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ExtraTrees Regression Model Training with Nested Cross-Validation

Trains ExtraTreesRegressor models using nested cross-validation with Bayesian
hyperparameter optimization. Supports resume functionality via JSON serialization.

Usage:
    # New run
    python train_extraTree_aldol_regression.py

    # Resume interrupted run
    python train_extraTree_aldol_regression.py --resume_dir results/run_nested_et_...

    # Test mode (faster execution)
    python train_extraTree_aldol_regression.py --test_mode
"""

import os
import time
import logging
import numpy as np
import pandas as pd
import json
import shutil
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn components
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import ExtraTreesRegressor # Changed to ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import VarianceThreshold

# Skopt for Bayesian Optimization
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Initialize a global logger
logger = logging.getLogger(__name__)

# --- UTILITY & SETUP CLASSES (from V4.7) ---

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle NumPy data types for serialization."""
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        elif isinstance(obj, np.floating): return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        elif isinstance(obj, np.bool_): return bool(obj)
        return super(NumpyEncoder, self).default(obj)

class InnerLoopCallback:
    """
    Callback to save the optimization history and best parameters for each inner loop.
    This provides detailed, real-time tracking for each outer fold's optimization process.
    """
    def __init__(self, fold_idx, reports_dir, param_names):
        self.fold_idx = fold_idx
        self.reports_dir = reports_dir
        self.param_names = param_names
        self.history_path = os.path.join(self.reports_dir, f"inner_loop_fold_{self.fold_idx}_history.json")
        self.best_params_path = os.path.join(self.reports_dir, f"inner_loop_fold_{self.fold_idx}_best.json")
        self.iteration_count = 0

    def __call__(self, res):
        """
        This method is called after each iteration of gp_minimize.
        `res` is an skopt `OptimizeResult` object.
        """
        self.iteration_count = len(res.x_iters)
        
        latest_params = {name: val for name, val in zip(self.param_names, res.x_iters[-1])}
        latest_score = res.func_vals[-1]
        logger.info(f"    [Inner Iter {self.iteration_count:03d}] CV RMSE: {latest_score:.4f}")

        history_data = []
        for params, score in zip(res.x_iters, res.func_vals):
            history_data.append({
                "params": {name: val for name, val in zip(self.param_names, params)},
                "score": score
            })
        
        with open(self.history_path, "w") as f:
            json.dump(history_data, f, indent=4, cls=NumpyEncoder)

        best_idx = np.argmin(res.func_vals)
        best_params = {name: val for name, val in zip(self.param_names, res.x_iters[best_idx])}
        best_info = {
            "best_iteration": int(best_idx + 1),
            "best_cv_rmse": res.fun,
            "best_params": best_params
        }
        with open(self.best_params_path, "w") as f:
            json.dump(best_info, f, indent=4, cls=NumpyEncoder)

# --- DATA PROCESSING FUNCTIONS ---

def ee2deltaG(ee_array, T_array):
    R = 8.314
    ee_array = np.clip(ee_array, None, 99.999)
    T_array_kelvin = np.array(T_array) + 273.15
    ratioRS_array = (100 + ee_array) / (100 - ee_array)
    deltaG_array = -np.log(ratioRS_array) * R * T_array_kelvin / (1000 * 4.184)
    return deltaG_array

def deltaG2ee(deltaG_array, T_array):
    R = 8.314
    T_array_kelvin = np.array(T_array) + 273.15
    ratioRS_array = np.exp(-deltaG_array * 1000 * 4.184 / (R * T_array_kelvin))
    ee_array = 100 * (ratioRS_array - 1) / (ratioRS_array + 1)
    return ee_array

def preprocess_data(data_path, num_test_rows=None):
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    if num_test_rows:
        logger.warning(f"--- TEST MODE: Using only the first {num_test_rows} rows. ---")
        df = df.head(num_test_rows)
    df["p1_ee"] = pd.to_numeric(df["p1_ee"], errors='coerce')
    df.dropna(subset=['p1_ee'], inplace=True)
    p1_ee_abs = np.abs(df['p1_ee'].values)
    p1_ee_abs = np.clip(p1_ee_abs, 0, 99.9)
    temperature = df['temperature'].values
    p1_deltaG_abs = ee2deltaG(p1_ee_abs, temperature)
    
    # 'temperature' is treated as a feature.
    non_feature_cols = ['p1_ee', 'cat_1_canonical_smiles', 'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles', 'product_1_canonical_smiles', 's12_a12_smiles']
    feature_cols = [col for col in df.columns if col not in non_feature_cols]
    X = df[feature_cols].copy()
    return X, p1_deltaG_abs, temperature, p1_ee_abs

# --- CORE MODELING & OPTIMIZATION ---

# Define the hyperparameter space for ExtraTreesRegressor
param_space = [
    Integer(50, 1200, name='n_estimators'),
    Integer(5, 50, name='max_depth'),
    Integer(2, 20, name='min_samples_split'),
    Integer(1, 20, name='min_samples_leaf'),
    Categorical(['sqrt', 'log2', 0.5, 0.7], name='max_features'),
    Categorical(['squared_error', 'absolute_error'], name='criterion'),
]
param_names = [p.name for p in param_space]


def run_nested_cv(settings):
    num_rows = 200 if settings.test_mode else None
    X_df, y_deltaG, temperature, y_ee = preprocess_data(settings.input_file, num_test_rows=num_rows)
    
    outer_cv = KFold(n_splits=settings.outer_folds, shuffle=True, random_state=settings.random_state)
    
    outer_loop_results = []
    start_fold = 0
    reports_dir = os.path.join(settings.output_dir, "reports")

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
        fold_start_time = time.time()
        
        current_fold_id = fold_idx + 1

        X_train_outer_df, X_test_outer_df = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_train_outer, y_test_outer = y_deltaG[train_idx], y_deltaG[test_idx]
        temp_train_outer, temp_test_outer = temperature[train_idx], temperature[test_idx]
        ee_train_outer, ee_test_outer = y_ee[train_idx], y_ee[test_idx]

        medians = X_train_outer_df.median()
        X_train_outer_df = X_train_outer_df.fillna(medians)
        X_test_outer_df = X_test_outer_df.fillna(medians)
        
        selector = VarianceThreshold(threshold=0.0).fit(X_train_outer_df)
        cols_to_keep = X_train_outer_df.columns[selector.get_support()]
        X_train_outer_df = X_train_outer_df[cols_to_keep]
        X_test_outer_df = X_test_outer_df[cols_to_keep]
        
        scaler = StandardScaler()
        X_train_outer_scaled = scaler.fit_transform(X_train_outer_df)
        X_test_outer_scaled = scaler.transform(X_test_outer_df)
        
        @use_named_args(dimensions=param_space)
        def objective_function(**params):
            # Using ExtraTreesRegressor
            model = ExtraTreesRegressor(
                random_state=settings.random_state, 
                n_jobs=-1, 
                bootstrap=False, # Fixed parameter for ExtraTrees
                **params
            )
            inner_cv = KFold(n_splits=settings.inner_folds, shuffle=True, random_state=settings.random_state)
            rmse_scores = -cross_val_score(model, X_train_outer_scaled, y_train_outer, cv=inner_cv, scoring='neg_root_mean_squared_error', n_jobs=1)
            return np.mean(rmse_scores)
        
        # --- Inner Loop Resume Logic (V4.7) ---
        x0_resume, y0_resume = None, None
        n_calls_for_this_fold = settings.n_iter_inner
        n_initial_for_this_fold = settings.n_initial_points
        skip_optimization = False
        
        inner_history_json_path = os.path.join(reports_dir, f"inner_loop_fold_{current_fold_id}_history.json")
        inner_history_csv_path = os.path.join(reports_dir, f"inner_loop_fold_{current_fold_id}_history.csv")

        if settings.resume_dir and os.path.exists(inner_history_json_path):
            logger.info(f"Found JSON history for fold {current_fold_id}. Resuming from JSON.")
            with open(inner_history_json_path, 'r') as f:
                history_data = json.load(f)
            
            if len(history_data) > 0:
                x0_resume = [[item['params'][p_name] for p_name in param_names] for item in history_data]
                y0_resume = [item['score'] for item in history_data]
                completed_iters = len(history_data)
                logger.info(f"Successfully loaded {completed_iters} iterations from JSON.")
                n_calls_for_this_fold = settings.n_iter_inner - completed_iters
                n_initial_for_this_fold = 0
        
        elif settings.resume_dir and os.path.exists(inner_history_csv_path):
            logger.warning(f"JSON history not found. Falling back to loading CSV for fold {current_fold_id}.")
            try:
                history_df = pd.read_csv(inner_history_csv_path)
                logger.info("--- STARTING CSV VALIDATION AND DEBUGGING ---")
                x0_resume_valid, y0_resume_valid = [], []
                param_space_map = {p.name: p for p in param_space}

                for index, row in history_df.iterrows():
                    logger.info(f"--- Validating Row {index} from CSV ---")
                    try:
                        point = []
                        for param_name in param_names:
                            dim = param_space_map[param_name]
                            val = row[param_name]
                            
                            logger.info(f"  Param: '{param_name}', Raw Value: '{val}' (type: {type(val)})")

                            if pd.isna(val): raise ValueError(f"Value is NaN.")
                            
                            if isinstance(dim, Integer):
                                converted_val = int(float(val))
                            elif isinstance(dim, Categorical):
                                try:
                                    num_val = float(val)
                                    converted_val = int(num_val) if num_val.is_integer() else num_val
                                except (ValueError, TypeError):
                                    converted_val = str(val) # Ensure it's a string
                            elif isinstance(dim, Real):
                                converted_val = float(val)
                            else:
                                converted_val = val
                            
                            logger.info(f"    --> Converted Value: '{converted_val}' (type: {type(converted_val)})")
                            
                            is_valid = converted_val in dim
                            logger.info(f"    --> Is value in defined space? {is_valid}")

                            if not is_valid:
                                raise ValueError(f"Value '{converted_val}' is not in the defined space: {dim.categories if isinstance(dim, Categorical) else (dim.low, dim.high)}")
                            
                            point.append(converted_val)

                        x0_resume_valid.append(point)
                        y0_resume_valid.append(row['objective_score_rmse'])
                        logger.info(f"--- Row {index} is VALID ---")

                    except Exception as e:
                        logger.warning(f"!!! Skipping corrupted or invalid row {index} in CSV history file. Reason: {e} !!!")
                
                logger.info("--- FINISHED CSV VALIDATION ---")
                
                if x0_resume_valid:
                    completed_iters = len(x0_resume_valid)
                    logger.info(f"Successfully loaded {completed_iters} valid past iterations from CSV.")
                    x0_resume, y0_resume = x0_resume_valid, y0_resume_valid
                    n_calls_for_this_fold = settings.n_iter_inner - completed_iters
                    n_initial_for_this_fold = 0
            except Exception as e:
                logger.error(f"Could not parse CSV history file {inner_history_csv_path}. Restarting optimization. Error: {e}")

        if n_calls_for_this_fold <= 0:
            logger.info(f"Inner loop for fold {current_fold_id} is already complete. Skipping optimization.")
            skip_optimization = True
            best_params_path = os.path.join(reports_dir, f"inner_loop_fold_{current_fold_id}_best.json")
            with open(best_params_path, 'r') as f:
                best_info = json.load(f)
            best_params_for_fold = best_info['best_params']
            best_inner_cv_rmse = best_info['best_cv_rmse']
        
        if not skip_optimization:
            logger.info(f"Starting inner Bayesian optimization with {n_calls_for_this_fold} iterations...")
            inner_loop_callback = InnerLoopCallback(current_fold_id, reports_dir, param_names)
            search_result = gp_minimize(
                func=objective_function, dimensions=param_space, x0=x0_resume, y0=y0_resume,
                n_calls=n_calls_for_this_fold, n_initial_points=n_initial_for_this_fold,
                random_state=settings.random_state + fold_idx, verbose=False, callback=[inner_loop_callback]
            )
            best_params_for_fold = {p.name: v for p, v in zip(param_space, search_result.x)}
            best_inner_cv_rmse = search_result.fun
            logger.info(f"Inner optimization for fold {current_fold_id} complete.")
        
        logger.info(f"Best inner-loop CV RMSE for fold {current_fold_id}: {best_inner_cv_rmse:.4f}")
        logger.info(f"Best parameters for this fold: {best_params_for_fold}")

        # Using ExtraTreesRegressor for the final model
        final_model = ExtraTreesRegressor(
            random_state=settings.random_state, 
            n_jobs=-1, 
            bootstrap=False, # Fixed parameter for ExtraTrees
            **best_params_for_fold
        )
        final_model.fit(X_train_outer_scaled, y_train_outer)
        
        y_pred_deltaG_raw = final_model.predict(X_test_outer_scaled)
        ee_pred = deltaG2ee(y_pred_deltaG_raw, temp_test_outer)
        ee_pred_clipped = np.clip(ee_pred, 0, 99.9)
        y_pred_deltaG_corrected = ee2deltaG(ee_pred_clipped, temp_test_outer)

        fold_metrics = {
            'fold': current_fold_id,
            'deltaG_rmse': np.sqrt(mean_squared_error(y_test_outer, y_pred_deltaG_corrected)),
            'deltaG_mae': mean_absolute_error(y_test_outer, y_pred_deltaG_corrected),
            'deltaG_r2': r2_score(y_test_outer, y_pred_deltaG_corrected),
            'ee_mae': mean_absolute_error(ee_test_outer, ee_pred_clipped),
            'ee_r2': r2_score(ee_test_outer, ee_pred_clipped),
            'best_inner_cv_rmse': best_inner_cv_rmse,
            'best_params': json.dumps(best_params_for_fold, cls=NumpyEncoder)
        }
        outer_loop_results.append(fold_metrics)
        
        pd.DataFrame(outer_loop_results).to_csv(progress_file, index=False)
        logger.info(f"Outer fold {current_fold_id} R²: {fold_metrics['deltaG_r2']:.4f}. Progress saved.")
        logger.info(f"Time for this fold: {(time.time() - fold_start_time)/60:.2f} minutes.")

    return pd.DataFrame(outer_loop_results)


def save_final_summary(results_df, settings):
    reports_dir = os.path.join(settings.output_dir, "reports")
    plots_dir = os.path.join(settings.output_dir, "plots")
    
    logger.info("--- Nested Cross-Validation Finished ---")
    logger.info("Calculating final performance summary...")

    summary_stats = results_df[['deltaG_r2', 'deltaG_rmse', 'ee_mae', 'ee_r2']].agg(['mean', 'std'])
    logger.info("\n" + summary_stats.to_string())
    summary_stats.to_csv(os.path.join(reports_dir, "final_performance_summary.csv"))

    plt.figure(figsize=(8, 6))
    sns.boxplot(y=results_df['deltaG_r2'])
    sns.swarmplot(y=results_df['deltaG_r2'], color=".25")
    plt.title(f"Distribution of R² Scores Across {settings.outer_folds} Outer Folds")
    plt.ylabel("Test Set R² Score (deltaG)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "final_r2_distribution.png"), dpi=300)
    plt.close()
    
    logger.info(f"Final summary and plots saved to: {settings.output_dir}")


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
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    
    if settings.resume_dir: logger.info(f"--- RESUMING NESTED CV RUN in {settings.output_dir} ---")
    else: logger.info("--- STARTING NEW NESTED CV RUN ---")
    if settings.test_mode: logger.warning("--- TEST MODE IS ACTIVE. Settings have been overridden for a quick run. ---")

    try:
        results_df = run_nested_cv(settings)
        save_final_summary(results_df, settings)
        logger.info(f"Pipeline completed successfully! Results saved to: {settings.output_dir}")
    except Exception as e:
        logger.error("An error occurred in the pipeline!", exc_info=True)
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-based ExtraTrees Training with Nested CV and Bayesian Optimization (V4.7-ET with Robust Resume).")
    
    parser.add_argument('--input_file', type=str, default='../descriptors/aldol_r_spoc_descriptors.csv', help='Path to the input CSV data file.')
    parser.add_argument('--base_output_dir', type=str, default='results/models_cpu_regression', help='Base directory to save model runs.')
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
        loaded_settings_dict['resume_dir'] = args.resume_dir
        loaded_settings_dict['test_mode'] = args.test_mode
        settings = argparse.Namespace(**loaded_settings_dict)
        settings.output_dir = args.resume_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = os.path.join(args.base_output_dir, f"run_nested_et_{timestamp}") # Changed name for clarity
        settings = args

    main(settings)
