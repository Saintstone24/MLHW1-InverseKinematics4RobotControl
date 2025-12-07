#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# --- RAPIDS GPU IMPORTS ---
try:
    import cupy as cp
    import cudf
    from cuml.ensemble import RandomForestRegressor
    from cuml.preprocessing import StandardScaler
except ImportError:
    print("RAPIDS (cuml/cudf/cupy) not found. Please ensure you are in a GPU enabled environment.")
    sys.exit(1)

# Keep sklearn for splitting/metrics as they are lightweight or not fully mirrored in cuML logic yet
from sklearn.model_selection import KFold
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
    from system_profiler import SystemProfiler
except ImportError:
    print("Error imports. Check folder structure.")
    sys.exit(1)

# --- CONFIG ---
RF_PARAM_GRID = {
    'n_estimators': [500, 1000],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

def get_combinations(grid, feature_modes):
    keys = list(grid.keys()) + ['feature_mode']
    return [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys[:-1]], feature_modes)]

def main():
    parser = argparse.ArgumentParser(description='RAPIDS cuML Random Forest Regressor')
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    # n_jobs is removed from args usage as cuML uses all GPU cores automatically
    parser.add_argument('--jobs', type=int, default=-1, help="Unused in GPU mode, kept for compatibility")
    args = parser.parse_args()

    # 1. Load Data
    # We keep pandas for loading to ensure compatibility with data_utils regex parsing
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)

    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    # 2. Load FK Model
    device = data_utils.get_device()
    fk_wrapper = None
    if args.fk_model:
        print(f"Loading FK Model from: {args.fk_model}")
        fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    # 3. Setup Grid Search
    modes = ['standard']
    combinations = get_combinations(RF_PARAM_GRID, modes)

    print(f"Starting GPU Grid Search over {len(combinations)} configs...")
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    results = []

    # Keep raw targets on CPU for splitting logic, convert later
    y_train_raw = df_train[dq_cols].values.astype(np.float32)
    base_prefix = data_utils.get_filename_prefix(args.train_csv, "rf_gs_gpu", df=df_train)

    with SystemProfiler(interval=0.5, plot_output=f"{base_prefix}_profile.png", csv_tag="rf_gs_gpu"):
        for idx, params in enumerate(combinations):
            print(f"[{idx+1}/{len(combinations)}] {params}")
            mode = params['feature_mode']

            # Feature Prep (Cpu -> numpy)
            X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

            fold_stats = {'r2': [], 'mse': [], 'cart_mse': []}

            for tr_ix, val_ix in kf.split(X_curr):
                # 1. Slice data on CPU (easier with sklearn KFold indices)
                X_tr_cpu, X_val_cpu = X_curr[tr_ix], X_curr[val_ix]
                y_tr_cpu, y_val_cpu = y_train_raw[tr_ix], y_train_raw[val_ix]

                # 2. Move to GPU (CuPy)
                X_tr_gpu = cp.asarray(X_tr_cpu)
                y_tr_gpu = cp.asarray(y_tr_cpu)
                X_val_gpu = cp.asarray(X_val_cpu)

                # 3. Scale Targets using cuML StandardScaler
                sc_y = StandardScaler(copy=False) # copy=False modifies in place if possible
                sc_y.fit(y_tr_gpu)
                y_tr_s_gpu = sc_y.transform(y_tr_gpu)

                # 4. Init cuML Model (HANDLE MULTI-OUTPUT BY LOOPING)
                rf_p = {k: v for k, v in params.items() if k in RF_PARAM_GRID}

                # Handling None for max_depth in cuML
                if rf_p.get('max_depth') is None:
                    rf_p.pop('max_depth', None)

                # cuML RF does not support multi-output natively.
                # We fit one model per target column (dq1, dq2, ...).
                n_outputs = y_tr_s_gpu.shape[1]
                models = []

                # 5. Fit on GPU (One model per output)
                for i in range(n_outputs):
                    model_i = RandomForestRegressor(**rf_p, random_state=42)
                    # Extract single column and ensure contiguous
                    y_target_i = cp.ascontiguousarray(y_tr_s_gpu[:, i])
                    model_i.fit(X_tr_gpu, y_target_i)
                    models.append(model_i)

                # 6. Predict on GPU (One model per output)
                preds_list = []
                for i, model_i in enumerate(models):
                    p_i = model_i.predict(X_val_gpu)
                    preds_list.append(p_i)

                # Stack predictions (N, n_outputs)
                pred_s_gpu = cp.column_stack(preds_list)

                # Inverse Transform
                pred_gpu = sc_y.inverse_transform(pred_s_gpu)

                # 7. Move predictions back to CPU for metrics/utils
                pred = cp.asnumpy(pred_gpu)

                # Metrics (sklearn metrics run on CPU numpy arrays)
                fold_stats['r2'].append(r2_score(y_val_cpu, pred))
                fold_stats['mse'].append(mean_squared_error(y_val_cpu, pred))

                if fk_wrapper:
                    df_val = df_train.iloc[val_ix]
                    q_c = df_val[q_cols].values
                    x_c = df_val[pos_cols].values
                    dx_t = df_val[vel_cols].values

                    # Compute cartesian error expects numpy arrays (pred is already numpy here)
                    c_mse, _ = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)
                    fold_stats['cart_mse'].append(c_mse)

            res_entry = {
                **params,
                'mean_r2': np.mean(fold_stats['r2']),
                'mean_mse': np.mean(fold_stats['mse'])
            }
            if fk_wrapper:
                res_entry['mean_cart_mse'] = np.mean(fold_stats['cart_mse'])

            results.append(res_entry)

    # 4. Save & Select Best
    res_df = data_utils.save_results_csv(results, f"{base_prefix}_results.csv")

    best = res_df.loc[res_df['mean_r2'].idxmax()]
    print("\n=== Best GPU Random Forest Configuration ===")
    print(best)

    # 5. Final Retraining
    print("\n--- Final Training on Full Dataset (GPU) ---")
    best_config = best.to_dict()
    mode = best_config['feature_mode']

    # Transform (CPU)
    X_train_final_cpu, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    X_test_final_cpu, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test_raw = df_test[dq_cols].values.astype(np.float32)

    # Move to GPU
    X_train_final_gpu = cp.asarray(X_train_final_cpu)
    y_train_raw_gpu = cp.asarray(y_train_raw)
    X_test_final_gpu = cp.asarray(X_test_final_cpu)

    # Scale Targets (GPU)
    sc_y = StandardScaler(copy=False)
    sc_y.fit(y_train_raw_gpu)
    y_train_s_gpu = sc_y.transform(y_train_raw_gpu)

    # Configure
    rf_p = {k: v for k, v in best_config.items() if k in RF_PARAM_GRID}

    # Type fixing
    if 'n_estimators' in rf_p: rf_p['n_estimators'] = int(rf_p['n_estimators'])
    if 'min_samples_split' in rf_p: rf_p['min_samples_split'] = int(rf_p['min_samples_split'])

    # Handle max_depth
    if 'max_depth' in rf_p:
        if pd.isna(rf_p['max_depth']):
             rf_p.pop('max_depth', None)
        else:
             rf_p['max_depth'] = int(rf_p['max_depth'])

    # Final Fit Loop (Multi-Output)
    n_outputs = y_train_s_gpu.shape[1]
    final_models = []

    for i in range(n_outputs):
        model_i = RandomForestRegressor(**rf_p, random_state=42)
        y_target_i = cp.ascontiguousarray(y_train_s_gpu[:, i])
        model_i.fit(X_train_final_gpu, y_target_i)
        final_models.append(model_i)

    # --- Predict on TRAIN (Overfitting Check) ---
    preds_tr_list = []
    for model_i in final_models:
        preds_tr_list.append(model_i.predict(X_train_final_gpu))

    pred_tr_s_gpu = cp.column_stack(preds_tr_list)
    pred_train_gpu = sc_y.inverse_transform(pred_tr_s_gpu)
    pred_train = cp.asnumpy(pred_train_gpu) # Back to CPU

    r2_tr = r2_score(y_train_raw, pred_train)
    print(f"Train R2: {r2_tr:.4f}")

    # --- Predict on TEST ---
    preds_test_list = []
    for model_i in final_models:
        preds_test_list.append(model_i.predict(X_test_final_gpu))

    pred_s_gpu = cp.column_stack(preds_test_list)
    pred_gpu = sc_y.inverse_transform(pred_s_gpu)
    pred = cp.asnumpy(pred_gpu) # Back to CPU

    r2 = r2_score(y_test_raw, pred)
    mse = mean_squared_error(y_test_raw, pred)

    c_mse = 0.0
    dx_achieved = np.zeros_like(y_test_raw)

    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_rf_best_gpu", df=df_train)

    if fk_wrapper:
        # Train Scatter
        q_c_tr = df_train[q_cols].values
        x_c_tr = df_train[pos_cols].values
        dx_t_tr = df_train[vel_cols].values
        _, dx_ach_tr = data_utils.compute_cartesian_error(pred_train, q_c_tr, x_c_tr, dx_t_tr, fk_wrapper, device)

        plot_utils.plot_scatter_analysis(
            pred_train, y_train_raw, dx_ach_tr, dx_t_tr,
            save_path=f"{file_prefix}_TRAIN_scatter.png",
            config=best_config
        )

        # Test Scatter
        q_c = df_test[q_cols].values
        x_c = df_test[pos_cols].values
        dx_t = df_test[vel_cols].values
        c_mse, dx_achieved = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)

        plot_utils.plot_scatter_analysis(
            pred, y_test_raw, dx_achieved, df_test[vel_cols].values,
            save_path=f"{file_prefix}_TEST_scatter.png",
            config=best_config
        )

    print(f"Final Test R2: {r2:.4f} | MSE: {mse:.6f} | CartMSE: {c_mse:.2e}")

if __name__ == "__main__":
    main()
