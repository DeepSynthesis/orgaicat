#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Evaluate ExtraTrees models on external test sets.

Workflow:
1. Train models using hyperparameters from 10 CV folds
2. Create ensemble predictions by averaging fold predictions  
3. Generate plots and metrics for each fold and ensemble
4. Save summary results identifying best model

Usage:
python evaluate_external_test_set_aldol.py
python evaluate_external_test_set_aldol.py --external_test_xlsx "/path/to/test.xlsx"
"""

import os
import json
import logging
import argparse
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from scipy.stats import pearsonr, spearmanr

# Sklearn components
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import VarianceThreshold

# RDKit components for descriptor generation
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit import rdBase
rdBase.DisableLog('rdApp.warning')

# Plotting libraries
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mticker

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# Utility functions

def ee2deltaG(ee_array, T_array):
    """Converts enantiomeric excess (%) to delta-deltaG (kcal/mol)."""
    R = 8.314
    ee_array = np.clip(ee_array, None, 99.999)
    T_array_kelvin = np.array(T_array) + 273.15
    ratioRS_array = (100 + ee_array) / (100 - ee_array)
    deltaG_array = -np.log(ratioRS_array) * R * T_array_kelvin / (1000 * 4.184)
    return deltaG_array

def deltaG2ee(deltaG_array, T_array):
    """Converts delta-deltaG (kcal/mol) to enantiomeric excess (%)."""
    R = 8.314
    T_array_kelvin = np.array(T_array) + 273.15
    ratioRS_array = np.exp(-deltaG_array * 1000 * 4.184 / (R * T_array_kelvin))
    ee_array = 100 * (ratioRS_array - 1) / (ratioRS_array + 1)
    return ee_array


# Descriptor generation functions

def generate_molecular_descriptor_block(smiles, fp_gen, nBits, rdkit_descs):
    """Generates unified descriptor block for a single SMILES string."""
    if not isinstance(smiles, str) or not smiles.strip(): return None
    mols = [Chem.MolFromSmiles(s) for s in smiles.split('.') if Chem.MolFromSmiles(s)]
    if not mols: return None

    total_ecfp = np.sum([np.array(fp_gen.GetFingerprint(m)) for m in mols], axis=0)
    total_maccs = np.sum([np.array(MACCSkeys.GenMACCSKeys(m)) for m in mols], axis=0)
    
    all_rdkit_descs = [np.nan_to_num([f(m) for f in rdkit_descs], nan=0.0, posinf=0.0, neginf=0.0) for m in mols]
    avg_rdkit = np.mean(all_rdkit_descs, axis=0)
    
    return np.concatenate([total_ecfp, total_maccs, avg_rdkit])

def generate_descriptors_for_df(df, radius=2, nBits=1024):
    """Generates full reaction descriptor set for a dataframe."""
    fp_generator = GetMorganGenerator(radius=radius, fpSize=nBits, includeChirality=True)
    rdkit_desc_calculators = [func for _, func in Descriptors.descList]
    rdkit_desc_names = [name for name, _ in Descriptors.descList]

    final_reaction_vectors = []
    valid_indices = []

    for idx, row in df.iterrows():
        try:
            cat_desc = generate_molecular_descriptor_block(row['cat_1_canonical_smiles'], fp_generator, nBits, rdkit_desc_calculators)
            r1_desc = generate_molecular_descriptor_block(row['reactant_1_canonical_smiles'], fp_generator, nBits, rdkit_desc_calculators)
            r2_desc = generate_molecular_descriptor_block(row['reactant_2_canonical_smiles'], fp_generator, nBits, rdkit_desc_calculators)
            prod_desc = generate_molecular_descriptor_block(row['product_1_canonical_smiles'], fp_generator, nBits, rdkit_desc_calculators)
            solv_add_desc = generate_molecular_descriptor_block(row['s12_a12_smiles'], fp_generator, nBits, rdkit_desc_calculators)

            if any(d is None for d in [cat_desc, r1_desc, r2_desc, prod_desc, solv_add_desc]):
                logger.warning(f"Skipping reaction index {idx} due to descriptor generation failure.")
                continue
            
            diff_desc = prod_desc - (r1_desc + r2_desc)
            final_vector = np.concatenate([cat_desc, solv_add_desc, diff_desc, [row['temperature']]])
            final_reaction_vectors.append(final_vector)
            valid_indices.append(idx)
        except Exception as e:
            logger.error(f"Error processing reaction index {idx}: {e}", exc_info=True)
            continue

    molecular_block_names = [f'ecfp_{i}' for i in range(nBits)] + \
                            [f'maccs_{i}' for i in range(167)] + \
                            [f'rdkit_{name}' for name in rdkit_desc_names]
    
    feature_names = [f'cat_{name}' for name in molecular_block_names] + \
                    [f'solv_{name}' for name in molecular_block_names] + \
                    [f'diff_{name}' for name in molecular_block_names] + \
                    ['temperature']

    result_df = pd.DataFrame(final_reaction_vectors, columns=feature_names)
    original_data_subset = df.loc[valid_indices].reset_index(drop=True)
    final_df = pd.concat([original_data_subset, result_df], axis=1)
    final_df = final_df.loc[:, ~final_df.columns.duplicated(keep='last')]
    
    return final_df


# Core workflow functions

def train_or_load_full_model(fold_idx, training_data_csv, cv_run_dir, model_artifacts_dir):
    """Trains model on full data for specific fold's hyperparameters, or loads if exists."""
    fold_model_dir = os.path.join(model_artifacts_dir, f"fold_{fold_idx}")
    os.makedirs(fold_model_dir, exist_ok=True)
    
    model_path = os.path.join(fold_model_dir, "final_model.joblib")
    scaler_path = os.path.join(model_artifacts_dir, "shared_scaler.joblib")
    features_path = os.path.join(model_artifacts_dir, "shared_features.json")
    medians_path = os.path.join(model_artifacts_dir, "shared_medians.joblib")

    if os.path.exists(model_path):
        logger.info(f"Loading existing model for Fold {fold_idx} from {model_path}")
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        medians = joblib.load(medians_path)
        with open(features_path, 'r') as f:
            final_features = json.load(f)
        return model, scaler, final_features, medians

    logger.info(f"No existing model for Fold {fold_idx}. Training new model.")

    df = pd.read_csv(training_data_csv)
    df["p1_ee"] = pd.to_numeric(df["p1_ee"], errors='coerce')
    df.dropna(subset=['p1_ee'], inplace=True)
    y = ee2deltaG(np.abs(df['p1_ee'].values), df['temperature'].values)
    
    non_feature_cols = ['p1_ee', 'cat_1_canonical_smiles', 'reactant_1_canonical_smiles', 
                        'reactant_2_canonical_smiles', 'product_1_canonical_smiles', 's12_a12_smiles']
    feature_cols = [col for col in df.columns if col not in non_feature_cols and col in df.columns]
    X = df[feature_cols].copy()

    medians = X.median()
    X = X.fillna(medians)
    
    selector = VarianceThreshold(threshold=0.0).fit(X)
    cols_to_keep = X.columns[selector.get_support()]
    X = X[cols_to_keep]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    params_path = os.path.join(cv_run_dir, "reports", f"inner_loop_fold_{fold_idx}_best.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"Best parameters file not found for Fold {fold_idx} at: {params_path}")
    
    with open(params_path, 'r') as f:
        hyperparameters = json.load(f)['best_params']
    logger.info(f"Loaded best hyperparameters for Fold {fold_idx}: {hyperparameters}")
    
    model = ExtraTreesRegressor(random_state=42, n_jobs=-1, bootstrap=False, **hyperparameters)
    model.fit(X_scaled, y)
    logger.info(f"Model training complete for Fold {fold_idx}.")

    joblib.dump(model, model_path)
    if not os.path.exists(scaler_path):
        joblib.dump(scaler, scaler_path)
        joblib.dump(medians, medians_path)
        with open(features_path, 'w') as f:
            json.dump(list(cols_to_keep), f)
        logger.info(f"Saved shared preprocessors to: {model_artifacts_dir}")
    
    return model, scaler, list(cols_to_keep), medians


def prepare_external_data(external_test_xlsx, current_run_output_dir):
    """Generates descriptors for external test set or loads if they exist."""
    descriptors_csv_path = os.path.join(current_run_output_dir, "external_test_descriptors.csv")
    if not os.path.exists(descriptors_csv_path):
        logger.info(f"Generating descriptors for the external test set from: {external_test_xlsx}")
        df_raw = pd.read_excel(external_test_xlsx)
        df_external = generate_descriptors_for_df(df_raw)
        df_external.to_csv(descriptors_csv_path, index=False)
        logger.info(f"Saved generated descriptors to: {descriptors_csv_path}")
    else:
        logger.info(f"Loading existing descriptors from: {descriptors_csv_path}")
        df_external = pd.read_csv(descriptors_csv_path)

    df_external["p1_ee"] = pd.to_numeric(df_external["p1_ee"], errors='coerce')
    df_external.dropna(subset=['p1_ee'], inplace=True)
    
    y_ee_test = np.abs(df_external['p1_ee'].values)
    temp_test = df_external['temperature'].values
    y_deltaG_test = ee2deltaG(y_ee_test, temp_test)
    
    return df_external, y_deltaG_test, y_ee_test, temp_test

def calculate_metrics(y_true_dg, y_pred_dg, y_true_ee, y_pred_ee):
    """Calculates performance metrics dictionary."""
    pearson_dG, spearman_dG, pearson_ee, spearman_ee = (0,0), (0,0), (0,0), (0,0)
    if len(y_true_dg) >= 2:
        pearson_dG = pearsonr(y_true_dg, y_pred_dg)
        spearman_dG = spearmanr(y_true_dg, y_pred_dg)
        pearson_ee = pearsonr(y_true_ee, y_pred_ee)
        spearman_ee = spearmanr(y_true_ee, y_pred_ee)
    
    return {
        "deltaG_metrics": {
            "r2": r2_score(y_true_dg, y_pred_dg),
            "rmse": np.sqrt(mean_squared_error(y_true_dg, y_pred_dg)),
            "mae": mean_absolute_error(y_true_dg, y_pred_dg),
            "pearson_r": pearson_dG[0],
            "spearman_rho": spearman_dG[0],
        },
        "ee_metrics": {
            "r2": r2_score(y_true_ee, y_pred_ee),
            "rmse": np.sqrt(mean_squared_error(y_true_ee, y_pred_ee)),
            "mae": mean_absolute_error(y_true_ee, y_pred_ee),
            "pearson_r": pearson_ee[0],
            "spearman_rho": spearman_ee[0],
        }
    }

# Plotting function
def _create_single_plot(x_data, y_data, title, x_label, y_label, annotation, output_path, plot_style='despined'):
    """Helper to create single scatter plot with specified styles."""
    
    professional_blue = '#1f77b4'

    # Style configuration
    if plot_style == 'grid':
        sns.set_theme(style="whitegrid", context="notebook", font_scale=2.0)
        line_color = 'black'
    else:
        sns.set_theme(style="ticks", context="notebook", font_scale=2.0)
        line_color = 'green'

    plt.figure(figsize=(8, 7))
    ax = sns.scatterplot(x=x_data, y=y_data, s=120, alpha=0.7, edgecolor='k', legend=False, color=professional_blue)
    
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, '--', color=line_color, lw=2.5, label='Ideal')
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    # Set tick intervals based on data range
    if "kcal/mol" in x_label:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(0.5))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    else:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))

    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)

    ax.text(0.05, 0.95, annotation, transform=ax.transAxes, fontsize=20,
             verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.5))
    
    ax.set_xlabel(x_label, fontsize=22)
    ax.set_ylabel(y_label, fontsize=22)
    ax.set_title(title, fontsize=24, pad=20)
    
    if plot_style == 'boxed':
        ax.tick_params(top=True, right=True, direction='in', width=1.5, length=7)
    elif plot_style == 'despined':
        sns.despine()
    # No action needed for 'grid' style

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def create_and_save_plots(y_true_dg, y_pred_dg, y_true_ee, y_pred_ee, metrics, base_title, output_dir):
    """Generates and saves all six plot variations."""
    dg_metrics = metrics['deltaG_metrics']
    dg_annotation = f'MAE = {dg_metrics["mae"]:.3f} kcal/mol\nPearson R = {dg_metrics["pearson_r"]:.3f}'
    ee_metrics = metrics['ee_metrics']
    ee_annotation = f'MAE = {ee_metrics["mae"]:.1f} %\nPearson R = {ee_metrics["pearson_r"]:.3f}'

    plot_configs = {
        'deltaG': (y_true_dg, y_pred_dg, r"$\Delta\Delta$G Observed (kcal/mol)", r"$\Delta\Delta$G Predicted (kcal/mol)", dg_annotation),
        'ee': (y_true_ee, y_pred_ee, "ee Observed (%)", "ee Predicted (%)", ee_annotation)
    }

    for data_type, (x, y, xlabel, ylabel, annotation) in plot_configs.items():
        for style in ['despined', 'boxed', 'grid']:
            filename = f"plot_{data_type}_{style}.png"
            _create_single_plot(x, y, base_title, xlabel, ylabel, annotation, os.path.join(output_dir, filename), plot_style=style)

    logger.info(f"Saved all 6 plot variations to: {output_dir}")


def main(args):
    """Main execution function that loops through test files."""
    
    # Iterate through each test file
    for xlsx_path in args.external_test_xlsx:
        logger.info(f"\n{'#'*30} STARTING EVALUATION FOR: {xlsx_path} {'#'*30}")

        # Create unique output directory for current file
        test_set_name = os.path.splitext(os.path.basename(xlsx_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_folder_name = f"{test_set_name}_{timestamp}"
        current_run_output_dir = os.path.join(args.output_dir, run_folder_name)
        os.makedirs(current_run_output_dir, exist_ok=True)
        logger.info(f"Created unique output directory for this run: {current_run_output_dir}")
        
        # Fixed path for model artifacts
        model_artifacts_dir = os.path.join(args.output_dir, "model_artifacts")

        # Prepare external test data
        df_external, y_deltaG_test, y_ee_test, temp_test = prepare_external_data(
            xlsx_path, current_run_output_dir
        )
        df_external['experimental_deltaG'] = y_deltaG_test


        all_fold_predictions_dg = []
        summary_results = {}

        # Process each fold
        for fold_idx in range(1, 11):
            logger.info(f"\n{'='*25} Processing Fold {fold_idx} {'='*25}")
            fold_output_dir = os.path.join(current_run_output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_output_dir, exist_ok=True)

            model, scaler, final_features, training_medians = train_or_load_full_model(
                fold_idx, args.training_data_csv, args.cv_run_dir, model_artifacts_dir
            )
            
            X_test_df = df_external[final_features].copy()
            X_test_df = X_test_df.fillna(training_medians)
            X_test_scaled = scaler.transform(X_test_df)

            y_pred_deltaG_raw = model.predict(X_test_scaled)
            ee_pred = deltaG2ee(y_pred_deltaG_raw, temp_test)
            ee_pred_clipped = np.clip(ee_pred, 0, 99.9)
            y_pred_deltaG_corrected = ee2deltaG(ee_pred_clipped, temp_test)
            
            all_fold_predictions_dg.append(y_pred_deltaG_corrected)

            metrics = calculate_metrics(y_deltaG_test, y_pred_deltaG_corrected, y_ee_test, ee_pred_clipped)
            summary_results[f"fold_{fold_idx}"] = metrics

            create_and_save_plots(
                y_deltaG_test, y_pred_deltaG_corrected, y_ee_test, ee_pred_clipped,
                metrics, f"Fold {fold_idx} Performance", fold_output_dir
            )

            df_external[f'predicted_deltaG_f{fold_idx}'] = y_pred_deltaG_corrected
            df_external[f'predicted_ee_f{fold_idx}'] = ee_pred_clipped
        
        # Process ensemble model
        logger.info(f"\n{'='*25} Processing Ensemble Model {'='*25}")
        ensemble_output_dir = os.path.join(current_run_output_dir, "ensemble_results")
        os.makedirs(ensemble_output_dir, exist_ok=True)

        ensemble_pred_dg = np.mean(np.array(all_fold_predictions_dg), axis=0)
        ensemble_pred_ee = deltaG2ee(ensemble_pred_dg, temp_test)
        ensemble_pred_ee_clipped = np.clip(ensemble_pred_ee, 0, 99.9)

        ensemble_metrics = calculate_metrics(y_deltaG_test, ensemble_pred_dg, y_ee_test, ensemble_pred_ee_clipped)
        summary_results["ensemble"] = ensemble_metrics

        create_and_save_plots(
            y_deltaG_test, ensemble_pred_dg, y_ee_test, ensemble_pred_ee_clipped,
            ensemble_metrics, "Ensemble Performance", ensemble_output_dir
        )
        
        # Save detailed Excel file
        output_columns = [
            'reactant_1_canonical_smiles', 'reactant_2_canonical_smiles', 
            'product_1_canonical_smiles', 's12_a12_smiles', 'cat_1_canonical_smiles',
            'temperature', 'p1_ee', 'experimental_deltaG'
        ]
        pred_cols = [col for col in df_external.columns if 'predicted' in col]
        df_results_excel = df_external[output_columns + pred_cols].copy()
        df_results_excel['predicted_deltaG_ensemble'] = ensemble_pred_dg
        df_results_excel['predicted_ee_ensemble'] = ensemble_pred_ee_clipped
        excel_results_path = os.path.join(current_run_output_dir, "all_predictions.xlsx")
        df_results_excel.to_excel(excel_results_path, index=False)
        logger.info(f"All prediction results saved to Excel file: {excel_results_path}")

        # Finalize and save summary
        best_fold_name = max(summary_results, key=lambda k: summary_results[k]['deltaG_metrics']['pearson_r'] if 'fold' in k else -float('inf'))
        summary_results['best_individual_model'] = {
            'name': best_fold_name,
            'metrics': summary_results[best_fold_name]
        }
        
        summary_path = os.path.join(current_run_output_dir, "summary_results.json")
        with open(summary_path, 'w') as f:
            json.dump(summary_results, f, indent=4)

        logger.info(f"Evaluation complete for {xlsx_path}. Summary saved to: {summary_path}")
        logger.info("\n--- Best Individual Model ---")
        logger.info(json.dumps(summary_results['best_individual_model'], indent=4))
        logger.info("\n--- Ensemble Model ---")
        logger.info(json.dumps(summary_results['ensemble'], indent=4))
        logger.info(f"{'#'*30} FINISHED EVALUATION FOR: {xlsx_path} {'#'*30}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multiple model folds and an ensemble on an external test set.")
    parser.add_argument(
        '--training_data_csv', 
        type=str, 
        default="../descriptor/aldol_r_spoc_descriptors.csv",
        help='Path to the full training data CSV file (with descriptors).'
    )
    parser.add_argument(
        '--external_test_xlsx', 
        type=str, 
        nargs='+',
        default=[
            "../../data/validation_data/validation_in_house_acetone.xlsx",
            "../../data/validation_data/validation_in_house_hydroxyacetone.xlsx",
            "../../data/validation_data/validation_new_literature_aldol.xlsx",
            "../../data/validation_data/validation_virtual_chemist.xlsx"
        ],
        help='One or more paths to the external test set Excel files to be evaluated.'
    )
    parser.add_argument(
        '--cv_run_dir', 
        type=str, 
        default="../03_train_model/results/models_cpu_regression/run_nested_cpu_20250809_164456--0.716--extratree-aldol/",
        help='Path to the directory of the completed nested CV run (e.g., "run_nested_cpu...").'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default="./results/validation_aldol",
        help='Base directory to save evaluation results for each run.'
    )
    
    parsed_args = parser.parse_args()
    main(parsed_args)

