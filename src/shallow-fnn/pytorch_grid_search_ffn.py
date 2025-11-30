#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

import matplotlib
matplotlib.use('Agg')

# Import Utils
utils_path = Path(__file__).resolve().parent.parent / 'utils'
sys.path.append(str(utils_path))
import data_utils
import plot_utils
try:
    from system_profiler import SystemProfiler
except ImportError:
    from contextlib import contextmanager
    @contextmanager
    def SystemProfiler(*args, **kwargs): yield None

# --- CONFIG ---
FFN_PARAM_RANGES = {
    'epochs': [20],
    'dropout': [0.1],
    'activation': ['tanh', 'relu'],
    'layers': [5],
    'units': [32, 64]
}

# --- FK DEFINITIONS ---
class FKModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers, hidden_dim, activation_name):
        super(FKModel, self).__init__()
        layers = []
        if activation_name == 'relu': act_fn = nn.ReLU
        elif activation_name == 'tanh': act_fn = nn.Tanh
        else: act_fn = nn.Tanh
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(act_fn())
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_fn())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)
    def forward(self, x): return self.network(x)

class ScaledFKWrapper(nn.Module):
    def __init__(self, raw_model, scalers, device):
        super(ScaledFKWrapper, self).__init__()
        self.raw_model = raw_model
        self.device = device
        x_mean = scalers.get('x_mean', scalers.get('X_mean'))
        x_scale = scalers.get('x_scale', scalers.get('X_scale'))
        y_mean = scalers.get('y_mean')
        y_scale = scalers.get('y_scale')
        self.q_mean = torch.tensor(x_mean, dtype=torch.float32).to(device)
        self.q_scale = torch.tensor(x_scale, dtype=torch.float32).to(device)
        self.pos_mean = torch.tensor(y_mean, dtype=torch.float32).to(device)
        self.pos_scale = torch.tensor(y_scale, dtype=torch.float32).to(device)

    def forward(self, q_raw):
        q_norm = (q_raw - self.q_mean) / self.q_scale
        pos_norm = self.raw_model(q_norm)
        pos_real = (pos_norm * self.pos_scale) + self.pos_mean
        return pos_real

# --- MODEL ---
class FFN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, units, activation, dropout):
        super(FFN, self).__init__()
        layers = []
        act_fn = nn.ReLU() if activation == 'relu' else nn.Tanh()
        layers.append(nn.Linear(input_dim, units))
        layers.append(act_fn)
        if dropout: layers.append(nn.Dropout(dropout))
        for _ in range(hidden_layers):
            layers.append(nn.Linear(units, units))
            layers.append(act_fn)
            if dropout: layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(units, output_dim))
        self.network = nn.Sequential(*layers)
    def forward(self, x): return self.network(x)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_fk_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = FKModel(**checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return ScaledFKWrapper(model, checkpoint['scalers'], device)

def compute_cartesian_mse(dq_pred, df_val, q_cols, pos_cols, vel_cols, fk_wrapper, device):
    """Computes dx using positional FK: x_next - x_curr"""
    q_curr = df_val[q_cols].values.astype(np.float32)
    x_curr = df_val[pos_cols].values.astype(np.float32)
    dx_tgt = df_val[vel_cols].values.astype(np.float32)

    with torch.no_grad():
        q_next = torch.tensor(q_curr + dq_pred, dtype=torch.float32).to(device)
        x_next = fk_wrapper(q_next).cpu().numpy()

    dx_pred = x_next - x_curr
    return mean_squared_error(dx_tgt, dx_pred)

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size=32, device='cpu'):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_ldr = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    history = []

    for epoch in range(epochs):
        model.train()
        for bx, by in train_ldr:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            v_loss = criterion(model(torch.tensor(X_val).to(device)), torch.tensor(y_val).to(device))
        history.append(v_loss.item())
    return history

def get_param_combinations(base_grid, feature_modes):
    keys = list(base_grid.keys()) + ['feature_mode']
    return [dict(zip(keys, v)) for v in itertools.product(*[base_grid[k] for k in keys[:-1]], feature_modes)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    args = parser.parse_args()

    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    print("\n--- Feature Selection ---")
    print("1.Standard 2.Reduction 3.Augmentation 4.All")
    c = input("Choice: ").strip()
    if c=='1': modes=['standard']
    elif c=='2': modes=['reduction']
    elif c=='3': modes=['augmentation']
    else: modes=['standard', 'reduction', 'augmentation']

    combinations = get_param_combinations(FFN_PARAM_RANGES, modes)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    device = get_device()

    fk_wrapper = None
    if args.fk_model:
        fk_wrapper = load_fk_model(args.fk_model, device)

    results = []
    y_train_full = df_train[dq_cols].values.astype(np.float32)

    print(f"Total combinations: {len(combinations)}")
    print(f"Using the following model for FK:\n{fk_wrapper}\n")
    print("="*50)

    with SystemProfiler(plot_output="ffn_gs_profile.png", print_report=False):
        for idx, params in enumerate(combinations):
            print(f"Training combination {idx}\n{params}\n")
            mode = params['feature_mode']
            X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

            fold_res = {'r2':[], 'mse':[], 'cart_mse':[]}

            for tr_ix, val_ix in kf.split(X_curr):
                X_tr, X_val = X_curr[tr_ix], X_curr[val_ix]
                y_tr, y_val = y_train_full[tr_ix], y_train_full[val_ix]

                sc_x, sc_y = StandardScaler(), StandardScaler()
                X_tr_s = sc_x.fit_transform(X_tr)
                y_tr_s = sc_y.fit_transform(y_tr)
                X_val_s = sc_x.transform(X_val)

                model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], params['layers'], params['units'], params['activation'], params['dropout'])
                train_model(model, X_tr_s, y_tr_s, X_val_s, sc_y.transform(y_val), params['epochs'], device=device)

                model.eval()
                with torch.no_grad():
                    pred_s = model(torch.tensor(X_val_s).to(device)).cpu().numpy()
                pred = sc_y.inverse_transform(pred_s)

                fold_res['r2'].append(r2_score(y_val, pred))
                fold_res['mse'].append(mean_squared_error(y_val, pred))

                if fk_wrapper:
                    df_val_fold = df_train.iloc[val_ix]
                    c_mse = compute_cartesian_mse(pred, df_val_fold, q_cols, pos_cols, vel_cols, fk_wrapper, device)
                    fold_res['cart_mse'].append(c_mse)

            res_entry = {**params, 'mean_r2': np.mean(fold_res['r2']), 'mean_mse': np.mean(fold_res['mse'])}
            if fk_wrapper: res_entry['mean_cart_mse'] = np.mean(fold_res['cart_mse'])
            results.append(res_entry)
            print(f"[{idx+1}] {mode[:4]} R2={res_entry['mean_r2']:.4f} CMSE={res_entry.get('mean_cart_mse', 0):.6f}")

    plot_utils.save_results_csv(results, "ffn_grid_search_results.csv")

    print("Retraining the top 3:")
    # 1. Convert results to DataFrame for easy sorting
    results_df = pd.DataFrame(results)

    # 2. Sort by Validation R2 (descending) or MSE (ascending)
    # We use R2 here as the primary metric
    top_3_configs = results_df.sort_values(by='mean_r2', ascending=False).head(3)

    print("\n=== TOP 3 MODELS CONFIGURATION ===")
    print(top_3_configs)

    # Define a list to store data for CSV export
    export_data = []

    print("\n=== EVALUATING TOP 3 MODELS ===")

    # Define targets once (Raw values for metrics)
    y_train_raw = df_train[dq_cols].values.astype(np.float32)
    y_test_raw = df_test[dq_cols].values.astype(np.float32)

    for rank, (index, row) in enumerate(top_3_configs.iterrows(), 1):
        config = row
        print(f"\nProcessing Rank #{rank}:\n{config}")

        # 1. DATA PREPARATION (Fixing the NameError)
        # We must regenerate features because 'standard' has 7 inputs, 'reduction' has 7 inputs but different data, etc.
        mode = config['feature_mode']
        X_train_raw, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
        X_test_raw, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)

        # 2. SCALING (Fit on Train, Apply to Test)
        scaler_X = StandardScaler().fit(X_train_raw)
        scaler_y = StandardScaler().fit(y_train_raw)

        X_train_s = scaler_X.transform(X_train_raw)
        y_train_s = scaler_y.transform(y_train_raw)
        X_test_s = scaler_X.transform(X_test_raw)
        y_test_s = scaler_y.transform(y_test_raw) # For validation loss logging only

        # 3. INITIALIZE MODEL (Using correct scaled dimensions)
        model = FFN(
            input_dim=X_train_s.shape[1],
            output_dim=y_train_s.shape[1],
            hidden_layers=int(config['layers']),
            units=int(config['units']),
            activation=config['activation'],
            dropout=config['dropout']
        )

        # 4. TRAIN (On FULL training set)
        print(f"Model Architecture:\n{model}")
        train_model(model, X_train_s, y_train_s, X_test_s, y_test_s,
                    epochs=int(config['epochs']), device=device)

        # 5. PREDICT (On Test Set)
        model.eval()
        with torch.no_grad():
            inputs = torch.tensor(X_test_s, dtype=torch.float32).to(device)
            dq_pred_scaled = model(inputs).cpu().numpy()

        # Inverse transform to get real radians
        dq_pred = scaler_y.inverse_transform(dq_pred_scaled)

        # 6. METRICS
        r2 = r2_score(y_test_raw, dq_pred)
        mse = mean_squared_error(y_test_raw, dq_pred)

        # 7. CARTESIAN CHECK
        cartesian_mse = 0.0
        dx_achieved = np.zeros_like(y_test_raw) # Placeholder size, effectively unused if no FK

        if fk_wrapper:
            # Calculate MSE
            cartesian_mse = compute_cartesian_mse(
                dq_pred, df_test, q_cols, pos_cols, vel_cols, fk_wrapper, device
            )

            # Calculate achieved dx for plotting
            q_curr = df_test[q_cols].values.astype(np.float32)
            x_curr = df_test[pos_cols].values.astype(np.float32)
            with torch.no_grad():
                q_next = torch.tensor(q_curr + dq_pred, dtype=torch.float32).to(device)
                x_next = fk_wrapper(q_next).cpu().numpy()
            dx_achieved = x_next - x_curr

        print(f"  -> Test R2: {r2:.4f} | Joint MSE: {mse:.2e} | Cartesian MSE: {cartesian_mse:.2e}")

        file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_ffn_grid_search")
        # 8. PLOTS & SAVING
        plot_filename = f"{file_prefix}_R2-{r2:.2f}_model_scatter.png"
        dx_target = df_test[vel_cols].values

        if fk_wrapper:
             plot_utils.plot_scatter_analysis(
                dq_pred, y_test_raw,
                dx_achieved, dx_target,
                save_path=plot_filename
            )

        export_data.append({
            'rank': rank,
            'config': str(config.to_dict()),
            'test_r2': r2,
            'joint_mse': mse,
            'cartesian_mse': cartesian_mse,
            'plot_file': plot_filename
        })

    # Save the summary CSV
    pd.DataFrame(export_data).to_csv(f"{file_prefix}_top3_models_summary.csv", index=False)
    print(f"\nDone. Summary saved to '{file_prefix}_top3_models_summary.csv'")

if __name__ == "__main__":
    main()
