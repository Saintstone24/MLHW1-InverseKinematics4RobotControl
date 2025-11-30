#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# --- Matplotlib Backend Fix ---
# Force 'Agg' backend to prevent "main thread is not in main loop" errors
# related to Tkinter when saving plots without a display.
import matplotlib
matplotlib.use('Agg')

from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# --- Import Setup for Utils ---
# Using pathlib to robustly find the utils folder (assuming it's a sibling or close relative)
# Adjust the .parent calls if your directory structure differs (e.g., src/scripts vs src/utils)
utils_path = Path(__file__).parent.parent / 'utils'

# If the script is run from a different location, we might need to look relative to CWD or __file__
# Adding the utils directory to sys.path
sys.path.append(str(utils_path))

# Import custom modules
import data_utils
import plot_utils
try:
    from system_profiler import SystemProfiler
except ImportError:
    print("Warning: system_profiler.py not found in utils. Profiling will be skipped.")
    # Dummy context manager fallback
    from contextlib import contextmanager
    @contextmanager
    def SystemProfiler(*args, **kwargs):
        yield None

def main():
    parser = argparse.ArgumentParser(description='KNN Predictor with Feature Engineering')
    parser.add_argument('train_csv', type=str, help='Path to training dataset')
    parser.add_argument('test_csv', type=str, help='Path to testing dataset')
    args = parser.parse_args()

    # --- Interactive Prompt ---
    print("\n--- Feature Engineering Configuration ---")
    print("1. Standard (Inputs: x, q, dx)")
    print("2. Feature Reduction (Inputs: q, dx -> Drops x)")
    print("3. Feature Augmentation (Inputs: x, q, sin(q), cos(q), dx)")

    while True:
        choice = input("Select mode (1/2/3): ").strip()
        if choice == '1':
            mode = 'standard'
            break
        elif choice == '2':
            mode = 'reduction'
            break
        elif choice == '3':
            mode = 'augmentation'
            break
        else:
            print("Invalid selection.")

    print(f"\nMode selected: {mode.upper()}")

    # Generate prefix for saving files
    file_prefix = data_utils.get_filename_prefix(args.train_csv, mode)
    print(f"Output filename prefix: {file_prefix}")

    # Define Profiler Outputs
    profile_plot_name = f"{file_prefix}_resource_profile.png"

    print("\n--- Starting Learning Process with Profiling ---")

    # Start Profiling
    with SystemProfiler(plot_output=profile_plot_name, csv_tag=file_prefix, print_report=True):

        # 1. Load & Process Data
        print(f"\nLoading Train: {args.train_csv}")
        X_train_raw, y_train_raw, dim_str, feat_names, ref_cols = data_utils.load_and_process_data(
            args.train_csv, mode, is_train=True
        )

        # ref_cols structure is (q_cols, dq_cols, pos_cols, vel_cols)
        # indices: 0=q, 1=dq, 2=pos, 3=vel

        print(f"Loading Test: {args.test_csv}")
        X_test_raw, y_test_raw, _, _, _ = data_utils.load_and_process_data(
            args.test_csv, mode, is_train=False,
            q_cols_ref=ref_cols[0],     # q columns
            pos_cols_ref=ref_cols[2],   # pos columns (index 2, not 1)
            vel_cols_ref=ref_cols[3]    # vel columns (index 3, not 2)
        )

        print(f"\nFinal Feature Set ({len(feat_names)}): {feat_names}")
        print(f"Train Samples: {len(X_train_raw)} | Test Samples: {len(X_test_raw)}")

        # 2. Scaling
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train = scaler_X.fit_transform(X_train_raw)
        y_train = scaler_y.fit_transform(y_train_raw)
        X_test = scaler_X.transform(X_test_raw)

        # 3. Grid Search
        k_range = range(1, 31)
        weights = ['uniform', 'distance']
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        results = []

        print("\nStarting Grid Search (5-Fold CV)...")

        for k, weight in itertools.product(k_range, weights):
            fold_r2 = []
            fold_mse = []

            knn = KNeighborsRegressor(n_neighbors=k, weights=weight, n_jobs=-1)

            for train_idx, val_idx in kf.split(X_train):
                X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
                y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]

                knn.fit(X_cv_train, y_cv_train)
                y_pred = knn.predict(X_cv_val)

                fold_r2.append(r2_score(y_cv_val, y_pred))
                fold_mse.append(mean_squared_error(y_cv_val, y_pred))

            results.append({
                'k': k,
                'weight': weight,
                'mean_r2': np.mean(fold_r2),
                'std_r2': np.std(fold_r2),
                'mean_mse': np.mean(fold_mse),
                'std_mse': np.std(fold_mse)
            })

        # 4. Save Results
        results_csv_name = f"{file_prefix}_knn_grid_search_results.csv"
        results_df = plot_utils.save_results_csv(results, results_csv_name)

        # Select Best Model
        best_row = results_df.loc[results_df['mean_r2'].idxmax()]
        best_k = int(best_row['k'])
        best_weight = best_row['weight']

        print("-" * 50)
        print(f"BEST CONFIG: K={best_k}, Weight='{best_weight}'")
        print(f"CV Mean R2: {best_row['mean_r2']:.4f}")
        print("-" * 50)

        # 5. Plots
        plot_utils.plot_grid_search_results(
            results_df, 'k', 'r2',
            f"{file_prefix}_knn_cv_performance_r2.png",
            group_col='weight'
        )
        plot_utils.plot_grid_search_results(
            results_df, 'k', 'mse',
            f"{file_prefix}_knn_cv_performance_mse.png",
            group_col='weight'
        )

        # 6. Final Test
        print("Retraining best model on FULL Train set...")
        best_model = KNeighborsRegressor(n_neighbors=best_k, weights=best_weight, n_jobs=-1)
        best_model.fit(X_train, y_train)

        print("Evaluating on External Test set...")
        y_test_pred_scaled = best_model.predict(X_test)
        y_test_pred_real = scaler_y.inverse_transform(y_test_pred_scaled)

        final_r2 = r2_score(y_test_raw, y_test_pred_real)
        final_mse = mean_squared_error(y_test_raw, y_test_pred_real)

        print(f"FINAL TEST R2:  {final_r2:.4f}")
        print(f"FINAL TEST MSE: {final_mse:.6f}")

        plot_title = f"KNN {mode.title()} (K={best_k})\nTest R2: {final_r2:.3f}"
        plot_utils.plot_scatter(
            y_test_raw, y_test_pred_real, plot_title,
            f"{file_prefix}_knn_best_test_scatter.png"
        )

if __name__ == "__main__":
    main()
