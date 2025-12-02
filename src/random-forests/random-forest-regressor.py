#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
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
    from system_profiler import SystemProfiler
except ImportError:
    print("Error imports. Check folder structure.")
    sys.exit(1)

# --- CONFIG ---
RF_PARAM_GRID = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

def get_combinations(grid, feature_modes):
    keys = list(grid.keys()) + ['feature_mode']
    return [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys[:-1]], feature_modes)]

def main():
    parser = argparse.ArgumentParser(description='Random Forest Regressor with Physics Validation')
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    parser.add_argument('--jobs', type=int, default=-1)
    args = parser.parse_args()

    # 1. Load Data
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
    # Random Forests handle high dimensionality well, so we test 'augmentation' too
    modes = ['standard', 'augmentation']
    combinations = get_combinations(RF_PARAM_GRID, modes)

    print(f"Starting Grid Search over {len(combinations)} configs...")
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    results = []

    y_train_raw = df_train[dq_cols].values.astype(np.float32)
    base_prefix = data_utils.get_filename_prefix(args.train_csv, "rf_gs", df=df_train)

    with SystemProfiler(interval=0.5, plot_output=f"{base_prefix}_profile.png", csv_tag="rf_gs"):
        for idx, params in enumerate(combinations):
            print(f"[{idx+1}/{len(combinations)}] {params}")
            mode = params['feature_mode']

            # Feature Prep
            X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

            fold_stats = {'r2': [], 'mse': [], 'cart_mse': []}

            for tr_ix, val_ix in kf.split(X_curr):
                X_tr, X_val = X_curr[tr_ix], X_curr[val_ix]
                y_tr, y_val = y_train_raw[tr_ix], y_train_raw[val_ix]

                # RF is scale-invariant but scaling targets helps comparison consistency
                sc_y = StandardScaler().fit(y_tr)
                y_tr_s = sc_y.transform(y_tr)

                # Init Model
                rf_p = {k: v for k, v in params.items() if k in RF_PARAM_GRID}
                model = RandomForestRegressor(**rf_p, n_jobs=args.jobs, random_state=42)
                model.fit(X_tr, y_tr_s)

                # Predict
                pred_s = model.predict(X_val)
                pred = sc_y.inverse_transform(pred_s)

                # Metrics
                fold_stats['r2'].append(r2_score(y_val, pred))
                fold_stats['mse'].append(mean_squared_error(y_val, pred))

                if fk_wrapper:
                    df_val = df_train.iloc[val_ix]
                    q_c = df_val[q_cols].values
                    x_c = df_val[pos_cols].values
                    dx_t = df_val[vel_cols].values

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
    print("\n=== Best Random Forest Configuration ===")
    print(best)

    # 5. Final Retraining
    print("\n--- Final Training on Full Dataset ---")
    best_config = best.to_dict()
    mode = best_config['feature_mode']

    X_train_final, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    X_test_final, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test_raw = df_test[dq_cols].values.astype(np.float32)

    # Scale Targets
    sc_y = StandardScaler().fit(y_train_raw)
    y_train_s = sc_y.transform(y_train_raw)

    # Configure & Train
    rf_p = {k: v for k, v in best_config.items() if k in RF_PARAM_GRID}
    # Fix types for sklearn (sometimes pandas ints become floats)
    if 'n_estimators' in rf_p: rf_p['n_estimators'] = int(rf_p['n_estimators'])
    if 'max_depth' in rf_p and pd.notna(rf_p['max_depth']): rf_p['max_depth'] = int(rf_p['max_depth'])
    if 'min_samples_split' in rf_p: rf_p['min_samples_split'] = int(rf_p['min_samples_split'])
    if pd.isna(rf_p.get('max_depth')): rf_p['max_depth'] = None

    final_model = RandomForestRegressor(**rf_p, n_jobs=args.jobs, random_state=42)
    final_model.fit(X_train_final, y_train_s)

    # --- Predict on TRAIN (Overfitting Check) ---
    pred_tr_s = final_model.predict(X_train_final)
    pred_train = sc_y.inverse_transform(pred_tr_s)
    r2_tr = r2_score(y_train_raw, pred_train)
    print(f"Train R2: {r2_tr:.4f}")

    # --- Predict on TEST ---
    pred_s = final_model.predict(X_test_final)
    pred = sc_y.inverse_transform(pred_s)

    r2 = r2_score(y_test_raw, pred)
    mse = mean_squared_error(y_test_raw, pred)

    c_mse = 0.0
    dx_achieved = np.zeros_like(y_test_raw)

    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_rf_best", df=df_train)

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
