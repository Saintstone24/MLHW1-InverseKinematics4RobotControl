#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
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
except ImportError:
    print("Error imports. Check folder structure.")
    sys.exit(1)

# --- Config ---
MOE_CONFIG = {
    'epochs': 80,
    'batch_size': 32,
    'learning_rate': 0.001,
    'layers': 3,
    'units': 64,
    'activation': 'tanh',
    'dropout': 0.1,
    'lambda_pinn': 1.0,
    'cv_splits': 5,
    'patience': 10
}

class ExpertModel(nn.Module):
    def __init__(self, input_dim, output_dim, config=MOE_CONFIG):
        super(ExpertModel, self).__init__()
        layers = []
        act_fn = nn.ReLU() if config['activation'] == 'relu' else nn.Tanh()

        layers.append(nn.Linear(input_dim, config['units']))
        layers.append(act_fn)
        if config['dropout'] > 0: layers.append(nn.Dropout(config['dropout']))

        for _ in range(config['layers'] - 1):
            layers.append(nn.Linear(config['units'], config['units']))
            layers.append(act_fn)
            if config['dropout'] > 0: layers.append(nn.Dropout(config['dropout']))

        layers.append(nn.Linear(config['units'], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x): return self.network(x)

def train_partition(df_part, config, fk_wrapper, device, q_cols, x_cols, dx_cols, dq_cols, dim_info):
    """Runs CV on a single partition."""
    kf = KFold(n_splits=config['cv_splits'], shuffle=True, random_state=42)
    stats = {'r2': [], 'mse': [], 'cart_mse': []}

    # Feature mode forced to standard because we need positions for partitioning logic usually
    # But here we rely on pre-parsed columns
    # We construct inputs: [x, q, dx] -> [dq]

    # Prepare X matrix: concat x, q, dx columns
    X_raw = df_part[x_cols + q_cols + dx_cols].values.astype(np.float32)
    y_raw = df_part[dq_cols].values.astype(np.float32)

    for tr_ix, val_ix in kf.split(X_raw):
        X_tr, X_val = X_raw[tr_ix], X_raw[val_ix]
        y_tr, y_val = y_raw[tr_ix], y_raw[val_ix]

        sc_x, sc_y = StandardScaler(), StandardScaler()
        X_tr_s = sc_x.fit_transform(X_tr)
        y_tr_s = sc_y.fit_transform(y_tr)
        X_val_s = sc_x.transform(X_val)
        y_val_s = sc_y.transform(y_val)

        loader_tr = data_utils.create_loader(X_tr_s, y_tr_s, config['batch_size'], shuffle=True)
        loader_val = data_utils.create_loader(X_val_s, y_val_s, config['batch_size'])

        model = ExpertModel(X_tr.shape[1], y_tr.shape[1], config).to(device)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        if config['lambda_pinn'] > 0:
            criterion = data_utils.PhysicsInformedLoss(
                fk_wrapper, sc_x, sc_y, config['lambda_pinn'], 'mse', dim_info, device
            )
        else:
            criterion = nn.MSELoss()

        stopper = data_utils.EarlyStopping(patience=config['patience'])

        for _ in range(config['epochs']):
            data_utils.train_epoch(model, loader_tr, criterion, optimizer, device)
            v_loss, _ = data_utils.evaluate(model, loader_val, criterion, device)
            stopper(v_loss)
            if stopper.early_stop: break

        # Eval
        model.eval()
        with torch.no_grad():
            p_s = model(torch.tensor(X_val_s, dtype=torch.float32).to(device)).cpu().numpy()
        pred = sc_y.inverse_transform(p_s)

        stats['r2'].append(r2_score(y_val, pred))
        stats['mse'].append(mean_squared_error(y_val, pred))

        # Cartesian Error
        df_val = df_part.iloc[val_ix]
        q_c = df_val[q_cols].values
        x_c = df_val[x_cols].values
        dx_t = df_val[dx_cols].values
        c_mse, _ = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)
        stats['cart_mse'].append(c_mse)

    return {k: np.mean(v) for k, v in stats.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('fk_model')
    parser.add_argument('--fill', type=int, default=0, help="Min samples per partition")
    args = parser.parse_args()

    device = data_utils.get_device()
    print(f"Device: {device}")

    # 1. Load & Parse
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)

    q_cols, dq_cols, x_cols, dx_cols, dim_str = data_utils.parse_columns(df_train)
    n_joints = len(q_cols)
    is_3d = (dim_str == "3D")

    # 2. Load FK
    print(f"Loading FK: {args.fk_model}")
    fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    # 3. Partition
    print("Partitioning Training Data...")
    partitions = data_utils.partition_dataset(df_train, q_cols)
    print(f"Found {len(partitions)} partitions.")

    prefix = data_utils.get_filename_prefix(args.train_csv, "moe_final", df=df_train)
    # 4. Fill
    if args.fill > 0:
        print(f"Augmenting to min {args.fill} samples...")
        partitions = data_utils.fill_partitions(partitions, args.fill, fk_wrapper, n_joints, is_3d, device)

    dim_info = {'n_pos': len(x_cols), 'n_q': len(q_cols)}

    # 5. Cross-Validation Loop
    print("\n--- Training Experts (CV) ---")
    cv_results = {}

    for mask, df_p in partitions.items():
        if len(df_p) < 20:
            print(f"Skipping partition {mask} (n={len(df_p)} too small)")
            continue

        print(f"Training Expert {mask} (n={len(df_p)})...")
        stats = train_partition(df_p, MOE_CONFIG, fk_wrapper, device, q_cols, x_cols, dx_cols, dq_cols, dim_info)
        cv_results[mask] = {
            'mse_mean': stats['mse'],
            'r2_mean': stats['r2'],
            'cart_mse_mean': stats['cart_mse']
        }
        print(f"  -> R2: {stats['r2']:.4f} | CMSE: {stats['cart_mse']:.2e}")

    if cv_results:
        plot_utils.plot_cv_results(cv_results, f"{prefix}_cv_results.png")
        plot_utils.plot_partition_results(
            {m: {'mse': v['mse_mean'], 'r2': v['r2_mean']} for m, v in cv_results.items()},
            f"{prefix}_partition_performance.png"
        )

    # 6. Final Training & Global Eval
    print("\n--- Final Global Evaluation ---")
    final_models = {}
    final_scalers = {}

    # Train final experts on full partition data
    for mask, df_p in partitions.items():
        if len(df_p) < 20: continue

        X_raw = df_p[x_cols + q_cols + dx_cols].values.astype(np.float32)
        y_raw = df_p[dq_cols].values.astype(np.float32)

        sc_x, sc_y = StandardScaler(), StandardScaler()
        X_s = sc_x.fit_transform(X_raw)
        y_s = sc_y.fit_transform(y_raw)

        loader = data_utils.create_loader(X_s, y_s, 32, True)
        model = ExpertModel(X_raw.shape[1], y_raw.shape[1], MOE_CONFIG).to(device)
        optim_fn = optim.Adam(model.parameters(), lr=MOE_CONFIG['learning_rate'])

        # Use simpler loss for final training or consistent physics loss
        crit = nn.MSELoss()

        for _ in range(MOE_CONFIG['epochs']):
            data_utils.train_epoch(model, loader, crit, optim_fn, device)

        final_models[mask] = model
        final_scalers[mask] = (sc_x, sc_y)

    # Evaluate on Test Set
    test_partitions = data_utils.partition_dataset(df_test, q_cols)
    all_pred, all_tgt = [], []
    all_dx_ach, all_dx_tgt = [], []

    for mask, df_tp in test_partitions.items():
        if mask not in final_models: continue # No expert for this region

        model = final_models[mask]
        sc_x, sc_y = final_scalers[mask]
        model.eval()

        X_test = df_tp[x_cols + q_cols + dx_cols].values.astype(np.float32)
        y_test = df_tp[dq_cols].values.astype(np.float32)

        X_ts_s = sc_x.transform(X_test)

        with torch.no_grad():
            p_s = model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
        pred = sc_y.inverse_transform(p_s)

        all_pred.append(pred)
        all_tgt.append(y_test)

        # Cartesian
        q_c = df_tp[q_cols].values
        x_c = df_tp[x_cols].values
        dx_t = df_tp[dx_cols].values

        _, dx_ach = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)
        all_dx_ach.append(dx_ach)
        all_dx_tgt.append(dx_t)

    if all_pred:
        full_pred = np.vstack(all_pred)
        full_tgt = np.vstack(all_tgt)
        full_dx_ach = np.vstack(all_dx_ach)
        full_dx_tgt = np.vstack(all_dx_tgt)

        g_mse = mean_squared_error(full_tgt, full_pred)
        g_r2 = r2_score(full_tgt, full_pred)

        print(f"Global Test R2: {g_r2:.4f} | MSE: {g_mse:.6f}")
        plot_utils.plot_global_results(g_mse, g_r2, f"{prefix}_global_results.png")
        plot_utils.plot_scatter_analysis(full_pred, full_tgt, full_dx_ach, full_dx_tgt, f"{prefix}_global_scatter.png", config=MOE_CONFIG)

        # Save unified model
        torch.save({
            'models': {m: mdl.state_dict() for m, mdl in final_models.items()},
            'scalers': final_scalers,
            'config': MOE_CONFIG
        }, f"{prefix}_experts_full.pth")
        print("Saved moe_experts_full.pth")

if __name__ == "__main__":
    main()
