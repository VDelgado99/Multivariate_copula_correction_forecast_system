# transformer.py
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from neuralforecast import NeuralForecast
from neuralforecast.models import iTransformer
from neuralforecast.losses.pytorch import MSE

def train_transformer_multivariate(
    df_train: pd.DataFrame,
    df_val: Optional[pd.DataFrame],
    target_vars: List[str],
    all_vars: List[str],
    horizon: int,
    input_size: int,
    hidden_size: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_steps: int,
    random_seed: int,
) -> Tuple[NeuralForecast, pd.DataFrame]:
    
    valid_vars = [v for v in all_vars if v in df_train['unique_id'].unique()]
    valid_targets = [v for v in target_vars if v in valid_vars]
    
    if not valid_targets:
        return None, pd.DataFrame()
    
    # Apply constraints to horizon and input_size based on training data
    n_train = len(df_train['ds'].unique())
    adjusted_horizon = min(horizon or 24, max(24, n_train // 2))
    adjusted_input_size = max(adjusted_horizon, min(input_size or 96, n_train // 2))
    
    # Calculate val_size for early stopping
    val_size = 0
    if df_val is not None and not df_val.empty:
        n_val = len(df_val['ds'].unique())
        val_size = min(adjusted_horizon * 2, n_val // 2)
    
    model = iTransformer(
        h=adjusted_horizon,
        input_size=adjusted_input_size,
        n_series=len(valid_vars),
        hidden_size=hidden_size,
        dropout=dropout,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_steps=max_steps,
        random_seed=random_seed,
        loss=MSE(),
    )
    
    nf = NeuralForecast(models=[model], freq=1)
    nf.fit(df=df_train, val_size=val_size)
    
    last_ds = df_train['ds'].max()
    futr_timestamps = np.arange(last_ds + 1, last_ds + 1 + adjusted_horizon)
    
    futr_dfs = []
    for var in valid_vars:
        var_futr = pd.DataFrame({'ds': futr_timestamps, 'unique_id': var})
        for col in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']:
            if col in df_train.columns:
                if col == 'hour_sin':
                    var_futr[col] = np.sin(2*np.pi*(futr_timestamps % 24)/24)
                elif col == 'hour_cos':
                    var_futr[col] = np.cos(2*np.pi*(futr_timestamps % 24)/24)
                elif col == 'dow_sin':
                    var_futr[col] = np.sin(2*np.pi*((futr_timestamps // 24) % 7)/7)
                elif col == 'dow_cos':
                    var_futr[col] = np.cos(2*np.pi*((futr_timestamps // 24) % 7)/7)
        futr_dfs.append(var_futr)
    
    futr_df = pd.concat(futr_dfs, ignore_index=True)
    preds = nf.predict(futr_df=futr_df)
    
    if 'unique_id' not in preds.columns:
        preds['unique_id'] = valid_vars[0]
    
    pred_col = next((c for c in preds.columns if c not in ['ds', 'unique_id', 'cutoff']), None)
    if pred_col:
        preds = preds.rename(columns={pred_col: 'iTransformer'})
    
    return nf, preds[preds['unique_id'].isin(valid_targets)] if not preds.empty else pd.DataFrame()