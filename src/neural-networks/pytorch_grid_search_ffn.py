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
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

import matplotlib
matplotlib.use('Agg')

# --- Imports ---
current_dir = Path(__file__).resolve().parent
utils_path = current_dir.parent / 'utils'
fk_path = current_dir.parent / 'forward-kinematics'
sys.path.append(str(utils_path))
sys.path.append(str(fk_path))

try:
    import data_utils
    import plot_utils
    import train_fk
    from system_profiler import SystemProfiler # New Import
except ImportError:
    print("Error imports. Check folder structure.")
    sys.exit(1)

# --- CONFIG ---
FFN_PARAM_RANGES = {
    'epochs': [70],
    'dropout': [0],
    'activation': ['tanh'],
    'layers': [3, 5],
    'units': [32, 64],
    'loss_type': ['mse'],
    'lambda_pinn': [0.0, 1.0, 10.0] # Test with and without Physics
}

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
    dim_info = {'n_pos': len(pos_cols), 'n_q': len(q_cols)}

    print("\n--- Feature Selection ---")
    print("1.Standard 2.Reduction 3.Augmentation 4.All")
    print("Defaulting to one")
    #########################################################
    # c = input("Choice: ").strip()                         #
    # if c=='1': modes=['standard']                         #
    # elif c=='2': modes=['reduction']                      #
    # elif c=='3': modes=['augmentation']                   #
    # else: modes=['standard', 'reduction', 'augmentation'] #
    #########################################################
    modes=['standard']

    combinations = get_param_combinations(FFN_PARAM_RANGES, modes)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    device = data_utils.get_device()

    fk_wrapper = None
    if args.fk_model:
        print(f"Loading FK Model from: {args.fk_model}")
        fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    results = []
    y_train_full = df_train[dq_cols].values.astype(np.float32)

    print(f"Total combinations: {len(combinations)}")
    base_prefix = data_utils.get_filename_prefix(args.train_csv, "ffn_gs", df_train)

    # --- Grid Search ---
    with SystemProfiler(interval=2.0, plot_output=f"{base_prefix}_profile.png", csv_tag="ffn_gs"):
        for idx, params in enumerate(combinations):
            print(f"[{idx+1}/{len(combinations)}] {params}")

            # Enforce Standard mode if PINN is used
            mode = params['feature_mode']
            if params['lambda_pinn'] > 0 and mode == 'reduction':
                print("  Skipping: PINN requires position (mode='standard')")
                continue

            X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

            fold_res = {'r2':[], 'mse':[], 'cart_mse':[]}

            for tr_ix, val_ix in kf.split(X_curr):
                X_tr, X_val = X_curr[tr_ix], X_curr[val_ix]
                y_tr, y_val = y_train_full[tr_ix], y_train_full[val_ix]

                sc_x, sc_y = StandardScaler(), StandardScaler()
                X_tr_s = sc_x.fit_transform(X_tr)
                y_tr_s = sc_y.fit_transform(y_tr)
                X_val_s = sc_x.transform(X_val)
                y_val_s_raw = y_val # keep raw for metrics, use transform for training if loss expects it?
                # Usually we train on scaled y.
                y_val_s = sc_y.transform(y_val)

                loader_tr = data_utils.create_loader(X_tr_s, y_tr_s, batch_size=32, shuffle=True)
                loader_val = data_utils.create_loader(X_val_s, y_val_s, batch_size=32)

                model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], params['layers'], params['units'], params['activation'], params['dropout']).to(device)
                optimizer = optim.Adam(model.parameters(), lr=0.001)

                # Loss Setup
                if params['lambda_pinn'] > 0 and fk_wrapper:
                    criterion = data_utils.PhysicsInformedLoss(
                        fk_wrapper, scaler_X=sc_x, scaler_y=sc_y,
                        lambda_pinn=params['lambda_pinn'],
                        base_loss=params['loss_type'],
                        dim_info=dim_info, device=device
                    )
                else:
                    criterion = nn.L1Loss() if params['loss_type'] == 'mae' else nn.MSELoss()

                for _ in range(params['epochs']):
                    data_utils.train_epoch(model, loader_tr, criterion, optimizer, device)

                # Evaluate Metrics
                model.eval()
                with torch.no_grad():
                    pred_s = model(torch.tensor(X_val_s, dtype=torch.float32).to(device)).cpu().numpy()
                pred = sc_y.inverse_transform(pred_s)

                fold_res['r2'].append(r2_score(y_val, pred))
                fold_res['mse'].append(mean_squared_error(y_val, pred))

                if fk_wrapper:
                    df_val_fold = df_train.iloc[val_ix]
                    q_curr = df_val_fold[q_cols].values
                    x_curr = df_val_fold[pos_cols].values
                    dx_tgt = df_val_fold[vel_cols].values

                    c_mse, _ = data_utils.compute_cartesian_error(pred, q_curr, x_curr, dx_tgt, fk_wrapper, device)
                    fold_res['cart_mse'].append(c_mse)

            res_entry = {**params, 'mean_r2': np.mean(fold_res['r2']), 'mean_mse': np.mean(fold_res['mse'])}
            if fk_wrapper: res_entry['mean_cart_mse'] = np.mean(fold_res['cart_mse'])
            results.append(res_entry)

    data_utils.save_results_csv(results, f"{base_prefix}_results.csv")

    # --- Top 3 Retraining ---
    print("\n=== RETRAINING TOP 3 ===")
    results_df = pd.DataFrame(results)
    if results_df.empty:
        print("No valid results found.")
        return

    top_3 = results_df.sort_values(by='mean_r2', ascending=False).head(3)

    y_train_raw = df_train[dq_cols].values.astype(np.float32)
    y_test_raw = df_test[dq_cols].values.astype(np.float32)

    export_data = []

    for rank, (index, row) in enumerate(top_3.iterrows(), 1):
        config = row.to_dict()
        print(f"Rank {rank}: {config}")

        mode = config['feature_mode']
        X_train_raw, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
        X_test_raw, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)

        sc_x = StandardScaler().fit(X_train_raw)
        sc_y = StandardScaler().fit(y_train_raw)

        X_tr_s = sc_x.transform(X_train_raw)
        y_tr_s = sc_y.transform(y_train_raw)
        X_ts_s = sc_x.transform(X_test_raw)

        loader_full = data_utils.create_loader(X_tr_s, y_tr_s, batch_size=32, shuffle=True)

        model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], int(config['layers']), int(config['units']), config['activation'], config['dropout']).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        if config['lambda_pinn'] > 0 and fk_wrapper:
            criterion = data_utils.PhysicsInformedLoss(
                fk_wrapper, scaler_X=sc_x, scaler_y=sc_y,
                lambda_pinn=config['lambda_pinn'],
                base_loss=config['loss_type'],
                dim_info=dim_info, device=device
            )
        else:
            criterion = nn.L1Loss() if config['loss_type'] == 'mae' else nn.MSELoss()

        for _ in range(int(config['epochs'])):
            data_utils.train_epoch(model, loader_full, criterion, optimizer, device)

        model.eval()
        with torch.no_grad():
            preds_s = model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
        preds = sc_y.inverse_transform(preds_s)

        r2 = r2_score(y_test_raw, preds)
        mse = mean_squared_error(y_test_raw, preds)

        c_mse = 0.0
        dx_achieved = np.zeros_like(y_test_raw)
        if fk_wrapper:
             q_curr = df_test[q_cols].values
             x_curr = df_test[pos_cols].values
             dx_tgt = df_test[vel_cols].values
             c_mse, dx_achieved = data_utils.compute_cartesian_error(preds, q_curr, x_curr, dx_tgt, fk_wrapper, device)

        print(f"  Test R2: {r2:.4f} | CartMSE: {c_mse:.2e}")
        rank_prefix = f"{base_prefix}_rank{rank}_{mode}"
        plot_filename = f"{rank_prefix}_scatter.png"
        dx_target = df_test[vel_cols].values
        if fk_wrapper:
            plot_utils.plot_scatter_analysis(preds, y_test_raw, dx_achieved, dx_target, save_path=plot_filename, config=config)

        export_data.append({**config, 'test_r2': r2, 'test_mse': mse, 'test_cart_mse': c_mse, 'plot': plot_filename})

    data_utils.save_results_csv(export_data, f"{base_prefix}_top3_summary.csv")

if __name__ == "__main__":
    main()
