# main.py
import sys
import io

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import torch
import numpy as np
import random
import pandas as pd
from typing import Dict
import json
import os

from config import Config
from prepare import prepare_data, to_long_format
from transformer import train_transformer_multivariate
from copula import Copula
from metrics import calculate_metrics, get_avg_metrics
from plots import plot_comparison
from save_utils import create_experiment_folder, save_predictions_wide, save_metadata, capture_terminal_output

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def run_pipeline(config: Config) -> Dict:
    experiment_folder = create_experiment_folder(config)
    tee = capture_terminal_output(experiment_folder)
    
    try:
        print("="*70)
        print("STARTING PIPELINE")
        print("="*70)
        print(f"Dataset: {config.dataset}")
        print(f"Output variables: {config.output_vars}")
        print("="*70 + "\n")
        
        set_seed(config.random_seed)
        print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}\n")
        
        with open(os.path.join(experiment_folder, 'config.json'), 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
        
        print("Preparing data...")
        df_train, df_val, df_test, valid_vars, scalers = prepare_data(
            dataset_name=config.dataset,
            input_vars=config.input_vars,
            output_vars=config.output_vars,
            normalize=config.normalize_data,
            split_ratios=config.split_ratios
        )
        
        feature_cols = [c for c in df_train.columns if c not in config.output_vars + ['ds']]
        df_train_long = to_long_format(df_train, feature_cols, config.output_vars, 0)
        df_val_long = to_long_format(df_val, feature_cols, config.output_vars, len(df_train))
        df_test_long = to_long_format(df_test, feature_cols, config.output_vars, len(df_train) + len(df_val))
        
        print(f"  Training: {len(df_train)} samples")
        print(f"  Validation: {len(df_val)} samples")
        print(f"  Test: {len(df_test)} samples\n")
        
        df_train_model = df_train_long[df_train_long['unique_id'].isin(config.output_vars)].copy()
        df_val_model = df_val_long[df_val_long['unique_id'].isin(config.output_vars)].copy()
        df_test_model = df_test_long[df_test_long['unique_id'].isin(config.output_vars)].copy()
        
        print("Training multivariate Transformer...")
        result_train = train_transformer_multivariate(
            df_train=df_train_model,
            df_val=None,
            target_vars=config.output_vars,
            all_vars=df_train_model['unique_id'].unique().tolist(),
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
        )
        
        if result_train[0] is None:
            return {'success': False}
        
        pred_col = next((c for c in result_train[1].columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        print("\nComputing training residuals...")
        resid_train = {}
        pred_train_dict = {}
        for var in config.output_vars:
            mask_train = df_train_model['unique_id'] == var
            mask_pred = result_train[1]['unique_id'] == var
            real = df_train_model.loc[mask_train, 'y'].values
            pred = result_train[1].loc[mask_pred, pred_col].values
            min_len = min(len(real), len(pred))
            resid_train[var] = (real[:min_len] - pred[:min_len]).astype(float)
            pred_train_dict[var] = pred[:min_len]
        
        min_len = min(len(resid_train[v]) for v in config.output_vars)
        resid_matrix = np.column_stack([resid_train[v][:min_len] for v in config.output_vars])
        
        if config.use_copulas:
            print(f"\nFitting {config.copula_type} copula...")
            copula = Copula(copula_type=config.copula_type)
            copula.fit(resid_matrix, config.output_vars, pred_train_dict)
        else:
            copula = None
            print("\nCopula disabled - using baseline predictions")
        
        print("\nGenerating validation predictions...")
        _, df_val_pred = train_transformer_multivariate(
            df_train=df_train_model,
            df_val=df_val_model,
            target_vars=config.output_vars,
            all_vars=df_train_model['unique_id'].unique().tolist(),
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
        )
        
        pred_col_val = next((c for c in df_val_pred.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        if config.use_copulas and copula is not None:
            print("  Applying copula correction to validation predictions...")
            pred_dict = {var: df_val_pred[df_val_pred['unique_id'] == var][pred_col_val].values for var in config.output_vars}
            for var in config.output_vars:
                corrected = copula.correct_predictions(pred_dict, var, config.correction_strength)
                if corrected is not None:
                    mask = df_val_pred['unique_id'] == var
                    indices = df_val_pred[mask].index
                    df_val_pred.loc[indices[:len(corrected)], pred_col_val] = corrected[:len(corrected)]
        
        df_train_full = pd.concat([df_train_model, df_val_model], ignore_index=True)
        
        print("\nGenerating test predictions (baseline)...")
        _, df_test_base = train_transformer_multivariate(
            df_train=df_train_full,
            df_val=df_test_model,
            target_vars=config.output_vars,
            all_vars=df_train_full['unique_id'].unique().tolist(),
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
        )
        
        pred_col_base = next((c for c in df_test_base.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        print("Generating test predictions (with copula)...")
        _, df_test_copula = train_transformer_multivariate(
            df_train=df_train_full,
            df_val=df_test_model,
            target_vars=config.output_vars,
            all_vars=df_train_full['unique_id'].unique().tolist(),
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
        )
        
        pred_col_copula = next((c for c in df_test_copula.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        if config.use_copulas and copula is not None:
            print("  Applying copula correction to test predictions...")
            pred_dict = {var: df_test_copula[df_test_copula['unique_id'] == var][pred_col_copula].values for var in config.output_vars}
            for var in config.output_vars:
                corrected = copula.correct_predictions(pred_dict, var, config.correction_strength)
                if corrected is not None:
                    mask = df_test_copula['unique_id'] == var
                    indices = df_test_copula[mask].index
                    df_test_copula.loc[indices[:len(corrected)], pred_col_copula] = corrected[:len(corrected)]
        
        def create_comparison(df_pred, df_actual):
            pred_col_comp = next((c for c in df_pred.columns if c not in ['ds', 'unique_id']), None)
            if not pred_col_comp:
                return pd.DataFrame()
            df_comp = df_actual.merge(df_pred[['ds', 'unique_id', pred_col_comp]], on=['ds', 'unique_id'], how='inner')
            return df_comp.rename(columns={'y': 'real', pred_col_comp: 'prediction'}).sort_values(['unique_id', 'ds']).reset_index(drop=True) if not df_comp.empty else pd.DataFrame()
        
        comp_val = create_comparison(df_val_pred, df_val_model)
        comp_test_base = create_comparison(df_test_base, df_test_model)
        comp_test_copula = create_comparison(df_test_copula, df_test_model)
        
        print("\nEvaluating...")
        metrics_val = calculate_metrics(comp_val, scalers)
        metrics_base = calculate_metrics(comp_test_base, scalers)
        metrics_copula = calculate_metrics(comp_test_copula, scalers)
        
        print("\nGenerating plots...")
        plot_comparison(
            df_corrected=comp_test_copula,
            df_baseline=comp_test_base,
            scalers=scalers,
            filename=os.path.join(experiment_folder, f"evaluation_{config.dataset}_test.png")
        )
        
        print("\nSaving outputs...")
        save_predictions_wide(comp_val, config.dataset, experiment_folder, "_val")
        save_predictions_wide(comp_test_base, config.dataset, experiment_folder, "_test_baseline")
        save_predictions_wide(comp_test_copula, config.dataset, experiment_folder, "_test_copula")
        
        metrics_df = pd.DataFrame([{'variable': var, **m} for var, m in metrics_copula.items()])
        metrics_df.to_csv(os.path.join(experiment_folder, 'metrics.csv'), index=False)
        
        print("\n" + "="*70)
        print("FINAL SUMMARY")
        print("="*70)
        print("\nTEST METRICS:")
        print("-" * 70)
        print(f"{'Variable':<20} {'Baseline MAE':<15} {'Copula MAE':<15} {'Improvement':<15}")
        print("-" * 70)
        
        for var in config.output_vars:
            m_base = metrics_base.get(var, {})
            m_copula = metrics_copula.get(var, {})
            mae_base = m_base.get('MAE', np.nan)
            mae_copula = m_copula.get('MAE', np.nan)
            if not np.isnan(mae_base) and not np.isnan(mae_copula) and mae_base > 0:
                improvement = (mae_base - mae_copula) / mae_base * 100
                print(f"{var:<20} {mae_base:<15.4f} {mae_copula:<15.4f} {improvement:>+14.1f}%")
            else:
                print(f"{var:<20} {mae_base if not np.isnan(mae_base) else 'N/A':<15} {mae_copula if not np.isnan(mae_copula) else 'N/A':<15} {'N/A':<15}")
        
        print("-" * 70)
        avg_base = get_avg_metrics(metrics_base)
        avg_copula = get_avg_metrics(metrics_copula)
        if avg_base and avg_copula and avg_base.get('MAE', 0) > 0:
            imp = (avg_base['MAE'] - avg_copula['MAE']) / avg_base['MAE'] * 100
            print(f"{'AVERAGE':<20} {avg_base['MAE']:<15.4f} {avg_copula['MAE']:<15.4f} {imp:>+14.1f}%")
        
        print("-" * 70)
        print(f"\nCopula applied: {config.copula_type}")
        if copula is not None and copula.is_fitted:
            n_vars = len(config.output_vars)
            print(f"  Copula with {n_vars}x{n_vars} correlation matrix")
            if copula.correlation_matrix is not None:
                for i, var1 in enumerate(config.output_vars):
                    for j, var2 in enumerate(config.output_vars):
                        if i < j:
                            corr = copula.correlation_matrix[copula.pred_indices[var1], copula.pred_indices[var2]]
                            print(f"     {var1} ↔ {var2}: {corr:.4f}")
        
        save_metadata(config, metrics_copula, config.dataset, experiment_folder)
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"Results saved to: {experiment_folder}")
        
        return {
            'success': True,
            'experiment_folder': experiment_folder,
            'metrics_val': metrics_val,
            'metrics_base': metrics_base,
            'metrics_copula': metrics_copula,
            'comparison_val': comp_val,
            'comparison_base': comp_test_base,
            'comparison_copula': comp_test_copula,
            'copula': copula,
        }
    
    finally:
        tee.close()
        print(f"Terminal output saved to: {os.path.join(experiment_folder, 'terminal_output.log')}")

if __name__ == "__main__":
    config = Config(
        use_copulas=True,
        copula_type='gaussian',
        correction_strength=0.1
    )
    run_pipeline(config)