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
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
import matplotlib
matplotlib.use('Agg')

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

SVR_PARAM_RANGES = {
    'kernel': ['rbf', 'poly'],
    'degree': [2, 3],
    'gamma': ['scale', 'auto'],
    'epsilon': [0.01, 0.1],
    'C': [1.0, 10.0, 50.0]
}

# --- FK MODEL (For Loading) ---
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

def load_fk_model(path):
    device = torch.device("cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = FKModel(**checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return ScaledFKWrapper(model, checkpoint['scalers'], device)

def compute_cartesian_metrics(dq_pred, df, q_cols, pos_cols, vel_cols, fk_wrapper):
    q_curr = df[q_cols].values.astype(np.float32)
    x_curr = df[pos_cols].values.astype(np.float32)
    dx_tgt = df[vel_cols].values.astype(np.float32)

    with torch.no_grad():
        q_next = torch.tensor(q_curr + dq_pred, dtype=torch.float32)
        x_next = fk_wrapper(q_next).numpy()

    dx_pred = x_next - x_curr

    mse = mean_squared_error(dx_tgt, dx_pred)
    mae = mean_absolute_error(dx_tgt, dx_pred)
    return mse, mae, dx_pred, dx_tgt

def get_param_combinations(base_grid, feature_modes):
    keys = list(base_grid.keys()) + ['feature_mode']
    combos = []
    for values in itertools.product(*[base_grid[k] for k in keys[:-1]], feature_modes):
        params = dict(zip(keys, values))
        if params['kernel'] != 'poly' and params['degree'] != base_grid['degree'][0]: continue
        combos.append(params)
    return combos

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('-j', '--jobs', type=int, default=-1)
    parser.add_argument('--fk_model', type=str, default=None)
    args = parser.parse_args()

    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    print("\n--- Mode: 1.Std 2.Red 3.Aug 4.All ---")
    c = input("Choice: ").strip()
    if c=='1': modes=['standard']
    elif c=='2': modes=['reduction']
    elif c=='3': modes=['augmentation']
    else: modes=['standard', 'reduction', 'augmentation']

    y_train = df_train[dq_cols].values.astype(np.float32)
    y_test = df_test[dq_cols].values.astype(np.float32)

    fk_wrapper = None
    if args.fk_model:
        fk_wrapper = load_fk_model(args.fk_model)

    combos = get_param_combinations(SVR_PARAM_RANGES, modes)
    results = []

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print(f"Training {len(combos)} distinct combinations")

    with SystemProfiler(plot_output="svr_gs_profile.png", print_report=False):
        for idx, params in enumerate(combos):
            mode = params['feature_mode']
            X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

            fold_stats = {'r2': [], 'mse': [], 'cart_mse': []}

            for tr_idx, val_idx in kf.split(X_curr):
                sc_x, sc_y = StandardScaler(), StandardScaler()
                X_tr_s = sc_x.fit_transform(X_curr[tr_idx])
                y_tr_s = sc_y.fit_transform(y_train[tr_idx])
                X_val_s = sc_x.transform(X_curr[val_idx])

                svr_args = {k: v for k, v in params.items() if k != 'feature_mode'}
                regr = MultiOutputRegressor(SVR(**svr_args), n_jobs=args.jobs)
                regr.fit(X_tr_s, y_tr_s)

                pred = sc_y.inverse_transform(regr.predict(X_val_s))
                fold_stats['r2'].append(r2_score(y_train[val_idx], pred))
                fold_stats['mse'].append(mean_squared_error(y_train[val_idx], pred))

                if fk_wrapper:
                    c_mse, _, _, _ = compute_cartesian_metrics(pred, df_train.iloc[val_idx], q_cols, pos_cols, vel_cols, fk_wrapper)
                    fold_stats['cart_mse'].append(c_mse)

            mean_r2 = np.mean(fold_stats['r2'])
            print(f"[{idx+1}] {mode[:4]} R2={mean_r2:.4f}")
            res = {**params, 'mean_r2': mean_r2, 'mean_mse': np.mean(fold_stats['mse'])}
            if fk_wrapper: res['mean_cart_mse'] = np.mean(fold_stats['cart_mse'])
            results.append(res)

    res_df = plot_utils.save_results_csv(results, "svr_results.csv")
    best = res_df.loc[res_df['mean_r2'].idxmax()]

    # Final Retraining
    print("\n--- Final Training ---")
    X_tr_fin, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, best['feature_mode'])
    X_ts_fin, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, best['feature_mode'])

    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_tr_s = sc_x.fit_transform(X_tr_fin)
    y_tr_s = sc_y.fit_transform(y_train)
    X_ts_s = sc_x.transform(X_ts_fin)

    svr_p = {k: v for k, v in best.items() if k in ['kernel', 'gamma', 'epsilon', 'C', 'degree']}
    if pd.isna(svr_p.get('degree')): del svr_p['degree']
    else: svr_p['degree'] = int(svr_p['degree'])

    final_model = MultiOutputRegressor(SVR(**svr_p), n_jobs=args.jobs)
    final_model.fit(X_tr_s, y_tr_s)
    pred_final = sc_y.inverse_transform(final_model.predict(X_ts_s))

    print(f"Final R2: {r2_score(y_test, pred_final):.4f}")

    if fk_wrapper:
        cmse, cmae, dx_p, dx_t = compute_cartesian_metrics(pred_final, df_test, q_cols, pos_cols, vel_cols, fk_wrapper)
        print(f"Cartesian MSE: {cmse:.6f}")
        plot_utils.plot_scatter_analysis(pred_final, y_test, dx_p, dx_t, "svr_cartesian_scatter.png")
        plot_utils.plot_error_distribution(dx_t, dx_p, "svr_cartesian_error.png")

if __name__ == "__main__":
    main()
