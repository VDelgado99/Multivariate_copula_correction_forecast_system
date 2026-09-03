# evaluation/plots.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def _denormalize(df: pd.DataFrame, scalers: Optional[Dict] = None) -> pd.DataFrame:
    if df is None or df.empty or scalers is None:
        return df
    
    df_out = df.copy()
    
    for var in df_out['unique_id'].unique():
        if var in scalers and scalers[var] is not None:
            mask = df_out['unique_id'] == var
            
            # Denormalize real values
            if 'real' in df_out.columns:
                real_vals = df_out.loc[mask, 'real'].values
                valid = ~np.isnan(real_vals)
                if valid.any():
                    real_clean = real_vals[valid].reshape(-1, 1)
                    real_orig = scalers[var].inverse_transform(real_clean).ravel()
                    real_full = np.full_like(real_vals, np.nan)
                    real_full[valid] = real_orig
                    df_out.loc[mask, 'real_original'] = real_full
            
            if 'prediction' in df_out.columns:
                pred_vals = df_out.loc[mask, 'prediction'].values
                valid = ~np.isnan(pred_vals)
                if valid.any():
                    pred_clean = pred_vals[valid].reshape(-1, 1)
                    pred_orig = scalers[var].inverse_transform(pred_clean).ravel()
                    pred_full = np.full_like(pred_vals, np.nan)
                    pred_full[valid] = pred_orig
                    df_out.loc[mask, 'pred_original'] = pred_full
    
    return df_out


def _calculate_metrics(real: np.ndarray, pred: np.ndarray) -> Dict:
    valid = ~(np.isnan(real) | np.isnan(pred))
    real = real[valid]
    pred = pred[valid]
    
    if len(real) < 2:
        return {'MAE': np.nan, 'RMSE': np.nan, 'SMAPE': np.nan, 'R2': np.nan}
    
    mae = mean_absolute_error(real, pred)
    rmse = np.sqrt(mean_squared_error(real, pred))
    r2 = r2_score(real, pred) if np.var(real) > 0 else np.nan
    
    epsilon = 1e-6
    smape = np.mean(200 * np.abs(pred - real) / (np.abs(real) + np.abs(pred) + epsilon))
    
    return {'MAE': mae, 'RMSE': rmse, 'SMAPE': smape, 'R2': r2}


def plot_comparison(
    df_corrected: pd.DataFrame,
    df_baseline: Optional[pd.DataFrame] = None,
    scalers: Optional[Dict] = None,
    title: str = "Forecast Comparison",
    filename: str = "comparison_plot.png",
    figsize: tuple = (15, 10)
):
    if df_corrected is None or df_corrected.empty:
        print("No data to plot")
        return
    
    df_corr = _denormalize(df_corrected, scalers)
    df_base = _denormalize(df_baseline, scalers) if df_baseline is not None else None
    
    if 'real_original' in df_corr.columns and 'pred_original' in df_corr.columns:
        real_col = 'real_original'
        pred_col_corr = 'pred_original'
        ylabel = 'Original value'
    else:
        real_col = 'real'
        pred_col_corr = 'prediction'
        ylabel = 'Normalized'
    
    vars_order = ['ele_load(kW)', 'heat_load(kW)', 'cool_load(kW)']
    all_vars = df_corr['unique_id'].unique()
    variables = [v for v in vars_order if v in all_vars]
    variables += [v for v in all_vars if v not in variables]
    
    n_vars = len(variables)
    if n_vars == 0:
        return
    
    n_cols = min(3, n_vars)
    n_rows = (n_vars + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_vars == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, var in enumerate(variables):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        df_var = df_corr[df_corr['unique_id'] == var].sort_values('ds')
        
        if real_col in df_var.columns:
            real = df_var[real_col].values
        else:
            real = np.array([])
        
        if pred_col_corr in df_var.columns:
            pred_corr = df_var[pred_col_corr].values
        else:
            pred_corr = np.array([])
        
        pred_base = np.full_like(real, np.nan) if len(real) > 0 else np.array([])
        if df_base is not None:
            df_base_var = df_base[df_base['unique_id'] == var].sort_values('ds')
            base_pred_col = 'pred_original' if 'pred_original' in df_base_var.columns else 'prediction'
            if base_pred_col in df_base_var.columns and len(real) > 0:
                ds_corr = df_var['ds'].values
                base_dict = dict(zip(df_base_var['ds'].values, df_base_var[base_pred_col].values))
                pred_base = np.array([base_dict.get(ds, np.nan) for ds in ds_corr])
        
        if len(real) > 0:
            ax.plot(range(len(real)), real, label='Real', linewidth=2, color='#808080')
        
        if len(pred_corr) > 0 and not np.all(np.isnan(pred_corr)):
            ax.plot(range(len(pred_corr)), pred_corr, label='Corrected', linestyle='--', 
                   linewidth=1.5, color='#ff7f0e')
        
        if len(pred_base) > 0 and not np.all(np.isnan(pred_base)):
            ax.plot(range(len(pred_base)), pred_base, label='Baseline', linestyle='--', 
                   linewidth=1.5, color='#1f77b4', alpha=0.7)
        
        metrics_corr = _calculate_metrics(real, pred_corr) if len(real) > 0 and len(pred_corr) > 0 else {}
        metrics_base = _calculate_metrics(real, pred_base) if len(real) > 0 and len(pred_base) > 0 else {}
        
        title_lines = [var]
        
        if metrics_base and not np.isnan(metrics_base.get('MAE', np.nan)):
            title_lines.append(
                f"Baseline: MAE={metrics_base['MAE']:.2f}, SMAPE={metrics_base['SMAPE']:.1f}%, R²={metrics_base['R2']:.3f}"
            )
        else:
            title_lines.append("Baseline: No data")
        
        if metrics_corr and not np.isnan(metrics_corr.get('MAE', np.nan)):
            title_lines.append(
                f"Corrected: MAE={metrics_corr['MAE']:.2f}, SMAPE={metrics_corr['SMAPE']:.1f}%, R²={metrics_corr['R2']:.3f}"
            )
        else:
            title_lines.append("Corrected: No data")
        
        ax.set_title('\n'.join(title_lines), fontsize=9)
        ax.set_xlabel('Timestep', fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
    
    for idx in range(len(variables), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {filename}")


def plot_losses(losses_history: Dict, filename: str = "losses_plot.png"):
    if not losses_history:
        print("No loss history to plot")
        return
    
    n_vars = len(losses_history)
    fig, axes = plt.subplots(1, n_vars, figsize=(14, 5))
    if n_vars == 1:
        axes = [axes]
    
    for idx, (var, data) in enumerate(losses_history.items()):
        if idx >= len(axes):
            break
        
        train_loss = data.get('train_loss', [])
        if train_loss:
            axes[idx].plot(train_loss, label='Train Loss', color='blue', alpha=0.7)
            axes[idx].set_yscale('log')
            axes[idx].set_xlabel('Step')
            axes[idx].set_ylabel('Loss (MSE)')
            axes[idx].set_title(f'{var} - Training Loss (final: {train_loss[-1]:.4f})')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        else:
            axes[idx].set_title(f'{var} - No loss data')
            axes[idx].text(0.5, 0.5, 'No loss data', ha='center', va='center')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss plot saved to: {filename}")