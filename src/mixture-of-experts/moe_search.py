#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import sys
import os
import itertools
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
    from system_profiler import SystemProfiler # New Import
except ImportError:
    print("Error imports. Check folder structure.")
    sys.exit(1)

# --- GRID SEARCH CONFIG ---
MOE_GRID = {
    'fill': [1000, 2500],           # Synthetic samples per expert
    'layers': [3],
    'units': [32],
    'lambda_pinn': [0.0, 1.0, 10.0],       # Physics weight
    'partition_mode': ['sign', 'quadrant'], # 'sign' = 2^n, 'quadrant' = 4^n
    'epochs': [70],
    'batch_size': [256],
    'lr': [0.001]
}

# --- MODEL DEFINITION ---
class ExpertModel(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(ExpertModel, self).__init__()
        layers = []
        act_fn = nn.Tanh()

        layers.append(nn.Linear(input_dim, config['units']))
        layers.append(act_fn)

        for _ in range(config['layers'] - 1):
            layers.append(nn.Linear(config['units'], config['units']))
            layers.append(act_fn)

        layers.append(nn.Linear(config['units'], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x): return self.network(x)

def get_combinations(grid):
    keys = list(grid.keys())
    vals = list(grid.values())
    return [dict(zip(keys, v)) for v in itertools.product(*vals)]

def train_and_eval_moe(config, df_train, df_test, fk_wrapper, q_cols, dq_cols, x_cols, dx_cols, device):
    """
    Trains a full MoE system for ONE configuration and returns Global metrics.
    """
    # 1. Partition (Using centralized util)
    partition_mode = config['partition_mode']
    partitions = data_utils.partition_dataset(df_train, q_cols, mode=partition_mode)

    # 2. Fill (Augment)
    n_joints = len(q_cols)
    is_3d = (len(x_cols) == 3)

    if config['fill'] > 0:
        # Augment partitions (Using centralized util)
        partitions = data_utils.fill_partitions(
            partitions, config['fill'], fk_wrapper,
            n_joints, is_3d, device, mode=partition_mode
        )

    # 3. Train Experts
    experts = {}
    scalers = {}
    dim_info = {'n_pos': len(x_cols), 'n_q': len(q_cols)}

    # Iterate through populated partitions
    for mask, df_p in partitions.items():
        if len(df_p) < 20: continue # Skip tiny partitions

        X_raw = df_p[x_cols + q_cols + dx_cols].values.astype(np.float32)
        y_raw = df_p[dq_cols].values.astype(np.float32)

        sc_x, sc_y = StandardScaler(), StandardScaler()
        X_s = sc_x.fit_transform(X_raw)
        y_s = sc_y.fit_transform(y_raw)

        loader = data_utils.create_loader(X_s, y_s, config['batch_size'], True)

        model = ExpertModel(X_raw.shape[1], y_raw.shape[1], config).to(device)
        optimizer = optim.Adam(model.parameters(), lr=config['lr'])

        if config['lambda_pinn'] > 0:
            crit = data_utils.PhysicsInformedLoss(fk_wrapper, sc_x, sc_y, config['lambda_pinn'], 'mse', dim_info, device)
        else:
            crit = nn.MSELoss()

        for _ in range(config['epochs']):
            data_utils.train_epoch(model, loader, crit, optimizer, device)

        experts[mask] = model
        scalers[mask] = (sc_x, sc_y)

    # 4. Global Evaluation on Test Set
    test_parts = data_utils.partition_dataset(df_test, q_cols, mode=partition_mode)

    all_pred, all_tgt = [], []
    all_dx_ach, all_dx_tgt = [], []

    for mask, df_tp in test_parts.items():
        if mask not in experts: continue

        model = experts[mask]
        sc_x, sc_y = scalers[mask]
        model.eval()

        X_test = df_tp[x_cols + q_cols + dx_cols].values.astype(np.float32)
        y_test = df_tp[dq_cols].values.astype(np.float32)

        X_ts_s = sc_x.transform(X_test)

        with torch.no_grad():
            p_s = model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
        pred = sc_y.inverse_transform(p_s)

        all_pred.append(pred)
        all_tgt.append(y_test)

        # Cartesian Check
        q_c = df_tp[q_cols].values
        x_c = df_tp[x_cols].values
        dx_t = df_tp[dx_cols].values

        _, dx_ach = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)
        all_dx_ach.append(dx_ach)
        all_dx_tgt.append(dx_t)

    if not all_pred: return None # Failed run

    full_pred = np.vstack(all_pred)
    full_tgt = np.vstack(all_tgt)
    full_dx_ach = np.vstack(all_dx_ach)
    full_dx_tgt = np.vstack(all_dx_tgt)

    g_r2 = r2_score(full_tgt, full_pred)
    g_mse = mean_squared_error(full_tgt, full_pred)
    g_cmse = mean_squared_error(full_dx_tgt, full_dx_ach)

    return {
        'r2': g_r2,
        'mse': g_mse,
        'cart_mse': g_cmse,
        'n_experts': len(experts)
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('fk_model')
    args = parser.parse_args()

    device = data_utils.get_device()

    # Load Data Once
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, x_cols, dx_cols, _ = data_utils.parse_columns(df_train)

    print(f"Loading FK: {args.fk_model}")
    fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    combinations = get_combinations(MOE_GRID)
    print(f"Starting Grid Search over {len(combinations)} configs...")

    base_prefix = data_utils.get_filename_prefix(args.train_csv, "moe_gs", df=df_train)

    results = []

    # WRAP GRID SEARCH IN PROFILER
    with SystemProfiler(interval=2.0, plot_output=f"{base_prefix}_profile.png", csv_tag=f"{base_prefix}_profile"):
        for i, config in enumerate(combinations):
            print(f"\n[{i+1}/{len(combinations)}] Testing: {config}")

            metrics = train_and_eval_moe(
                config, df_train, df_test, fk_wrapper,
                q_cols, dq_cols, x_cols, dx_cols, device
            )

            if metrics:
                print(f"  -> R2: {metrics['r2']:.4f} | CMSE: {metrics['cart_mse']:.2e} | Experts: {metrics['n_experts']}")
                results.append({**config, **metrics})
            else:
                print("  -> Failed (No experts trained)")

    # Save Results
    if results:
        res_df = data_utils.save_results_csv(results, f"{base_prefix}_results.csv")

        # Best Config
        best = res_df.loc[res_df['r2'].idxmax()]
        print("\n=== Best MoE Configuration ===")
        print(best)

if __name__ == "__main__":
    main()
