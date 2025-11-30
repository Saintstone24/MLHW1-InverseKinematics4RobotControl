#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
import torch
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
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
    print("Error imports.")
    sys.exit(1)

SVR_PARAM_RANGES = {
    'kernel': ['rbf'],
    'gamma': ['scale'],
    'C': [10.0]
}

def get_param_combinations(base_grid, feature_modes):
    keys = list(base_grid.keys()) + ['feature_mode']
    return [dict(zip(keys, v)) for v in itertools.product(*[base_grid[k] for k in keys[:-1]], feature_modes)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    parser.add_argument('--jobs', type=int, default=-1)
    args = parser.parse_args()

    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    # Simplified mode selection for SVR
    modes = ['standard', 'reduction']

    combinations = get_param_combinations(SVR_PARAM_RANGES, modes)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    device = data_utils.get_device()

    fk_wrapper = None
    if args.fk_model:
        fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    results = []
    y_train = df_train[dq_cols].values.astype(np.float32)

    print(f"Testing {len(combinations)} SVR configs...")

    for idx, params in enumerate(combinations):
        print(f"[{idx+1}] {params}")
        mode = params['feature_mode']
        X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

        fold_stats = {'r2':[], 'mse':[], 'cart_mse':[]}

        for tr_ix, val_ix in kf.split(X_curr):
            X_tr, X_val = X_curr[tr_ix], X_curr[val_ix]
            y_tr, y_val = y_train[tr_ix], y_train[val_ix]

            sc_x, sc_y = StandardScaler(), StandardScaler()
            X_tr_s = sc_x.fit_transform(X_tr)
            y_tr_s = sc_y.fit_transform(y_tr)
            X_val_s = sc_x.transform(X_val)

            # Clean params for SVR
            svr_p = {k: v for k, v in params.items() if k in ['kernel','gamma','C','epsilon','degree']}

            model = MultiOutputRegressor(SVR(**svr_p), n_jobs=args.jobs)
            model.fit(X_tr_s, y_tr_s)

            pred_s = model.predict(X_val_s)
            pred = sc_y.inverse_transform(pred_s)

            fold_stats['r2'].append(r2_score(y_val, pred))
            fold_stats['mse'].append(mean_squared_error(y_val, pred))

            if fk_wrapper:
                df_val = df_train.iloc[val_ix]
                q_curr = df_val[q_cols].values
                x_curr = df_val[pos_cols].values
                dx_tgt = df_val[vel_cols].values
                c_mse, _ = data_utils.compute_cartesian_error(pred, q_curr, x_curr, dx_tgt, fk_wrapper, device)
                fold_stats['cart_mse'].append(c_mse)

        res = {**params, 'mean_r2': np.mean(fold_stats['r2'])}
        if fk_wrapper: res['mean_cart_mse'] = np.mean(fold_stats['cart_mse'])
        results.append(res)

    data_utils.save_results_csv(results, "svr_results.csv")

    # Best Model Retraining
    best = max(results, key=lambda x: x['mean_r2'])
    print(f"\nBest SVR: {best}")

    X_tr_fin, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, best['feature_mode'])
    X_ts_fin, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, best['feature_mode'])
    y_test = df_test[dq_cols].values.astype(np.float32)

    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_tr_s = sc_x.fit_transform(X_tr_fin)
    y_tr_s = sc_y.fit_transform(y_train)
    X_ts_s = sc_x.transform(X_ts_fin)

    svr_p = {k: v for k, v in best.items() if k in ['kernel','gamma','C','epsilon','degree']}
    final_model = MultiOutputRegressor(SVR(**svr_p), n_jobs=args.jobs)
    final_model.fit(X_tr_s, y_tr_s)

    pred_s = final_model.predict(X_ts_s)
    pred = sc_y.inverse_transform(pred_s)

    r2 = r2_score(y_test, pred)
    mse = mean_squared_error(y_test, pred)

    dx_achieved = np.zeros_like(y_test)
    c_mse = 0.0
    if fk_wrapper:
        q_curr = df_test[q_cols].values
        x_curr = df_test[pos_cols].values
        dx_tgt = df_test[vel_cols].values
        c_mse, dx_achieved = data_utils.compute_cartesian_error(pred, q_curr, x_curr, dx_tgt, fk_wrapper, device)

        plot_utils.plot_scatter_analysis(pred, y_test, dx_achieved, dx_tgt, "svr_final_scatter.png", config=best)

    print(f"Final R2: {r2:.4f} | CartMSE: {c_mse:.2e}")

if __name__ == "__main__":
    main()
