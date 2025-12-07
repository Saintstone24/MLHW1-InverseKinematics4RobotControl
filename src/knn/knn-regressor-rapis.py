#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_predict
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

# --- CUML / SKLEARN SELECTION ---
try:
    import cupy as cp
    from cuml.neighbors import KNeighborsRegressor as CuKNeighborsRegressor
    print(">> RAPIDS cuML detected. Using GPU acceleration.")

    class CuMLKNNWrapper(CuKNeighborsRegressor):
        """
        Wrapper to make cuML KNN compatible with sklearn's cross_val_predict.
        Ensures outputs are converted back to Numpy (CPU) immediately.
        """
        def predict(self, X):
            # Pass through to parent predict
            preds = super().predict(X)
            # Convert CuPy/cuDF to Numpy
            if hasattr(preds, 'get'):
                return preds.get()
            elif hasattr(preds, 'to_numpy'):
                return preds.to_numpy()
            return preds

    KNeighborsRegressor = CuMLKNNWrapper
    USING_CUML = True

except ImportError:
    print(">> RAPIDS cuML not found. Falling back to scikit-learn (CPU).")
    from sklearn.neighbors import KNeighborsRegressor
    USING_CUML = False

# --- CONFIG ---
KNN_PARAM_GRID = {
    'n_neighbors': [3, 5, 7, 10, 15, 20],
    'weights': ['uniform', 'distance'],
    'p': [1, 2] # 1=Manhattan, 2=Euclidean
}

def get_combinations(grid, feature_modes):
    keys = list(grid.keys()) + ['feature_mode']
    return [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys[:-1]], feature_modes)]

def main():
    parser = argparse.ArgumentParser(description='KNN Regressor with Physics Validation')
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    parser.add_argument('--jobs', type=int, default=-1)
    args = parser.parse_args()

    # 1. Load Data
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)

    # Parse columns using unified util
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    # 2. Load FK Model (Optional)
    device = data_utils.get_device()
    fk_wrapper = None
    if args.fk_model:
        print(f"Loading FK Model from: {args.fk_model}")
        fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    # 3. Setup Grid Search
    # KNN is sensitive to dimensions, so we try reduction vs standard
    modes = ['standard', 'reduction']
    combinations = get_combinations(KNN_PARAM_GRID, modes)

    print(f"Starting Grid Search over {len(combinations)} configs...")
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    results = []

    y_train_raw = df_train[dq_cols].values.astype(np.float32)

    base_prefix = data_utils.get_filename_prefix(args.train_csv, "knn_gs", df=df_train)
    for idx, params in enumerate(combinations):
        print(f"[{idx+1}/{len(combinations)}] {params}")
        mode = params['feature_mode']

        # Transform Features
        X_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)

        fold_stats = {'r2': [], 'mse': [], 'cart_mse': []}

        for tr_ix, val_ix in kf.split(X_curr):
            X_tr, X_val = X_curr[tr_ix], X_curr[val_ix]
            y_tr, y_val = y_train_raw[tr_ix], y_train_raw[val_ix]

            # KNN requires scaling for distance metrics
            sc_x, sc_y = StandardScaler(), StandardScaler()
            X_tr_s = sc_x.fit_transform(X_tr)
            y_tr_s = sc_y.fit_transform(y_tr)
            X_val_s = sc_x.transform(X_val)

            # Init & Train KNN
            # extract knn specific params
            knn_p = {k: v for k, v in params.items() if k in KNN_PARAM_GRID}

            if USING_CUML:
                # cuML doesn't use n_jobs, uses GPU
                model = KNeighborsRegressor(**knn_p)
            else:
                model = KNeighborsRegressor(**knn_p, n_jobs=args.jobs)

            model.fit(X_tr_s, y_tr_s)

            # Predict
            pred_s = model.predict(X_val_s)
            pred = sc_y.inverse_transform(pred_s)

            # Metrics
            fold_stats['r2'].append(r2_score(y_val, pred))
            fold_stats['mse'].append(mean_squared_error(y_val, pred))

            # Cartesian Check
            if fk_wrapper:
                df_val = df_train.iloc[val_ix]
                q_c = df_val[q_cols].values
                x_c = df_val[pos_cols].values
                dx_t = df_val[vel_cols].values

                c_mse, _ = data_utils.compute_cartesian_error(pred, q_c, x_c, dx_t, fk_wrapper, device)
                fold_stats['cart_mse'].append(c_mse)

        # Aggregate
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
    print("\n=== Best KNN Configuration ===")
    print(best)

    # 5. Final "Retraining"
    print("\n--- Final Training on Full Dataset ---")
    best_config = best.to_dict()
    mode = best_config['feature_mode']

    # Prepare Data
    X_train_final, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    X_test_final, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test_raw = df_test[dq_cols].values.astype(np.float32)

    sc_x = StandardScaler().fit(X_train_final)
    sc_y = StandardScaler().fit(y_train_raw)

    X_tr_s = sc_x.transform(X_train_final)
    y_tr_s = sc_y.transform(y_train_raw)
    X_ts_s = sc_x.transform(X_test_final)

    # Train (Actual final model for Test set)
    knn_p = {k: v for k, v in best_config.items() if k in KNN_PARAM_GRID}
    # Clean up numpy types if any
    if 'n_neighbors' in knn_p: knn_p['n_neighbors'] = int(knn_p['n_neighbors'])
    if 'p' in knn_p: knn_p['p'] = int(knn_p['p'])

    if USING_CUML:
        final_model = KNeighborsRegressor(**knn_p)
        # For cross_val_predict with cuML, n_jobs must be None/1 to avoid CUDA context issues
        cv_jobs = None
    else:
        final_model = KNeighborsRegressor(**knn_p, n_jobs=args.jobs)
        cv_jobs = args.jobs

    final_model.fit(X_tr_s, y_tr_s)

    # --- Predict on TRAIN set (Modified: Use Cross-Validation) ---
    print("Generating Cross-Validated predictions for Train Scatter plot...")

    # NOTE: cross_val_predict clones the estimator.
    # With CuMLKNNWrapper, it will use the GPU for each fold.
    pred_train_s = cross_val_predict(final_model, X_tr_s, y_tr_s, cv=5, n_jobs=cv_jobs)
    pred_train = sc_y.inverse_transform(pred_train_s)

    r2_train = r2_score(y_train_raw, pred_train)
    mse_train = mean_squared_error(y_train_raw, pred_train)
    print(f"Train CV Metrics -> R2: {r2_train:.4f} | MSE: {mse_train:.6f}")

    # --- Predict on TEST set (Standard) ---
    pred_s = final_model.predict(X_ts_s)
    # Ensure numpy (in case it wasn't wrapped or called directly)
    if hasattr(pred_s, 'get'): pred_s = pred_s.get()

    pred = sc_y.inverse_transform(pred_s)

    # Final Metrics
    r2 = r2_score(y_test_raw, pred)
    mse = mean_squared_error(y_test_raw, pred)

    c_mse = 0.0
    dx_achieved = np.zeros_like(y_test_raw)

    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_knn_best", df=df_train)

    if fk_wrapper:
        # Train Scatter (using CV predictions)
        q_c_tr = df_train[q_cols].values
        x_c_tr = df_train[pos_cols].values
        dx_t_tr = df_train[vel_cols].values
        _, dx_ach_tr = data_utils.compute_cartesian_error(pred_train, q_c_tr, x_c_tr, dx_t_tr, fk_wrapper, device)

        plot_utils.plot_scatter_analysis(
            pred_train, y_train_raw, dx_ach_tr, dx_t_tr,
            save_path=f"{file_prefix}_TRAIN_CV_scatter.png",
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
