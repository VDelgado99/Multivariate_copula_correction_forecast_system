# save_utils.py
import pandas as pd
from datetime import datetime
import json
import os
import sys
import codecs

def create_experiment_folder(config) -> str:
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    folder_name = f"{config.copula_type}_str{config.correction_strength}_{date_str}"
    os.makedirs(folder_name, exist_ok=True)
    return folder_name

def save_predictions_wide(df_comparison: pd.DataFrame, dataset_name: str, folder: str, suffix: str = ""):
    if df_comparison is None or df_comparison.empty:
        return
    
    df_wide = df_comparison.pivot(index='ds', columns='unique_id', values=['real', 'prediction']).reset_index()
    df_wide.columns = ['ds'] + [f"{c[0]}_{c[1]}" for c in df_wide.columns[1:]]
    df_wide.to_csv(os.path.join(folder, f"predictions_wide_{dataset_name}{suffix}.csv"), index=False)

def save_metadata(config, metrics: dict, dataset_name: str, folder: str, save_path: str = 'experiments.csv'):
    record = {
        'timestamp': datetime.now().isoformat(),
        'dataset': dataset_name,
        'copula_type': config.copula_type,
        'correction_strength': config.correction_strength,
        'hyperparams': json.dumps(vars(config)),
        'metrics': json.dumps(metrics),
        'copula_applied': config.use_copulas,
        'experiment_folder': folder
    }
    
    df_exp = pd.DataFrame([record])
    try:
        existing = pd.read_csv(save_path)
        df_exp_all = pd.concat([existing, df_exp], ignore_index=True)
        df_exp_all.to_csv(save_path, index=False)
    except FileNotFoundError:
        df_exp.to_csv(save_path, index=False)
    df_exp.to_csv(os.path.join(folder, save_path), index=False)

class Tee:
    def __init__(self, filename, mode='w', encoding='utf-8'):
        self.file = codecs.open(filename, mode, encoding=encoding)
        self.stdout = sys.stdout
        sys.stdout = self
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
    
    def write(self, message):
        try:
            self.stdout.write(message)
        except UnicodeEncodeError:
            self.stdout.write(message.encode('ascii', errors='replace').decode('ascii'))
        try:
            self.file.write(message)
        except UnicodeEncodeError:
            self.file.write(message.encode('utf-8', errors='replace').decode('utf-8'))
        self.file.flush()
    
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    
    def close(self):
        if hasattr(self, 'file') and self.file:
            self.file.close()
        if hasattr(self, 'stdout'):
            sys.stdout = self.stdout

def capture_terminal_output(folder: str, filename: str = "terminal_output.log"):
    return Tee(os.path.join(folder, filename))