#!/usr/bin/env python3
import argparse
import itertools
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
import time

# --- Matplotlib Backend Fix ---
import matplotlib
matplotlib.use('Agg')

from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# --- Import Utils ---
utils_path = Path(__file__).parent.parent / 'utils'
sys.path.append(str(utils_path))

import data_utils
import plot_utils
try:
    from system_profiler import SystemProfiler
except ImportError:
    # Fallback if profiler missing
    from contextlib import contextmanager
    @contextmanager
    def SystemProfiler(*args, **kwargs): yield None

# --- HYPERPARAMETER CONFIGURATION ---
# Modify these ranges as needed
SVR_PARAM_RANGES = {
    'kernel': ['linear', 'rbf', 'poly'],
    'degree': [2, 3, 4],             # Only used for 'poly'
    'gamma': ['scale', 'auto'],      # Used for 'rbf', 'poly'
    'epsilon': [0.01, 0.1],
    'C': [0.1, 1.0, 10.0]
}

def get_param_combinations(base_grid, feature_modes):
    """
    Generates a list of parameter dictionaries.
    Handles conditional parameters (e.g., degree is only for poly).
    """
    keys = list(base_grid.keys())
    # Add feature_mode to the grid generation
    keys.append('feature_mode')

    combos = []

    # Iterate over all combinations
    for values in itertools.product(*[base_grid[k] for k in keys[:-1]], feature_modes):
        params = dict(zip(keys, values))

        # Optimization: Skip invalid combinations to save time
        if params['kernel'] != 'poly' and params['degree'] != base_grid['degree'][0]:
            # If kernel is not poly, degree doesn't matter.
            # Keep only one version (e.g., degree=2) to avoid duplicate runs
            continue

        combos.append(params)

    return combos

def main():
    parser = argparse.ArgumentParser(description='SVR Regressor for Robot Control')
    parser.add_argument('train_csv', type=str, help='Path to training dataset')
    parser.add_argument('test_csv', type=str, help='Path to testing dataset')
    args = parser.parse_args()

    # 1. Initial Data Analysis
    if not os.path.exists(args.train_csv) or not os.path.exists(args.test_csv):
        print("Error: Input files not found.")
        sys.exit(1)

    df_train_preview = pd.read_csv(args.train_csv)
    df_test_preview = pd.read_csv(args.test_csv)

    print(f"Train Size: {len(df_train_preview)} rows")
    print(f"Test Size:  {len(df_test_preview)} rows")

    # 2. Interactive Feature Selection
    print("\n--- Feature Engineering Configuration ---")
    print("1. Standard (Inputs: x, q, dx)")
    print("2. Feature Reduction (Inputs: q, dx -> Drops x)")
    print("3. Feature Augmentation (Inputs: x, q, sin(q), cos(q), dx)")
    print("4. Add to Grid Search (Test all above modes)")

    feature_modes_to_test = []
    mode_label = ""

    while True:
        choice = input("Select mode (1-4): ").strip()
        if choice == '1':
            feature_modes_to_test = ['standard']
            mode_label = "standard"
            break
        elif choice == '2':
            feature_modes_to_test = ['reduction']
            mode_label = "reduction"
            break
        elif choice == '3':
            feature_modes_to_test = ['augmentation']
            mode_label = "augmentation"
            break
        elif choice == '4':
            feature_modes_to_test = ['standard', 'reduction', 'augmentation']
            mode_label = "grid_features"
            break
        else:
            print("Invalid selection.")

    # 3. Data Loading
    # We load raw data first, transformations happen inside the loop/prep
    # We use 'augmentation' mode loading to get ALL possible columns (x, q, sin, cos, dx)
    # Then we filter them based on the specific mode being tested.
    print(f"\nLoading Data (Base Mode: Augmentation to load full feature set)...")

    X_train_full, y_train, dim_str, feat_names_full, ref_cols = data_utils.load_and_process_data(
        args.train_csv, mode='augmentation', is_train=True
    )

    # ref_cols structure is (q_cols, dq_cols, pos_cols, vel_cols)
    # indices: 0=q, 1=dq, 2=pos, 3=vel

    X_test_full, y_test, _, _, _ = data_utils.load_and_process_data(
        args.test_csv, mode='augmentation', is_train=False,
        q_cols_ref=ref_cols[0],     # q columns
        pos_cols_ref=ref_cols[2],   # pos columns (index 2, not 1)
        vel_cols_ref=ref_cols[3]    # vel columns (index 3, not 2)
    )

    # Helper to slice columns based on mode
    # feat_names_full contains: [Pos(x,y,z), Q(q1..), Sin.., Cos.., Vel(dx..)]
    # We need to map column indices for each mode
    def get_X_for_mode(X_in, mode):
        # Based on data_utils structure:
        # Augmentation returns: [Pos, Q, Sin, Cos, Vel]
        # Standard needs: [Pos, Q, Vel]
        # Reduction needs: [Q, Vel]

        # We need indices. Let's rely on ref_cols sizes to calc offsets.
        q_cols, dq_cols, pos_cols, vel_cols = ref_cols
        n_pos = len(pos_cols)
        n_q = len(q_cols)
        n_vel = len(vel_cols)
        n_aug = n_q * 2 # sin + cos

        # Current Layout in X_in (Augmentation Mode):
        # [Pos (0:n_pos), Q (n_pos:n_pos+n_q), Sin/Cos (...), Vel (...)]
        # Note: data_utils.transform_features appends lists.
        # Order in utils: concat([pos, q, vel, sin, cos]) -- Wait, check utils source.
        # Checking logic:
        # features_df = df[q_cols + vel_cols]
        # if not reduction: concat([pos, features_df]) -> [pos, q, vel]
        # if augmentation: features_df['sin']... -> [pos, q, vel, sin, cos]

        # Indices:
        # Pos: 0 to n_pos
        # Q: n_pos to n_pos+n_q
        # Vel: n_pos+n_q to n_pos+n_q+n_vel
        # Aug: n_pos+n_q+n_vel to End

        idx_pos_start = 0
        idx_pos_end = n_pos
        idx_q_start = idx_pos_end
        idx_q_end = idx_q_start + n_q
        idx_vel_start = idx_q_end
        idx_vel_end = idx_vel_start + n_vel
        idx_aug_start = idx_vel_end

        if mode == 'augmentation':
            return X_in # Already full
        elif mode == 'standard':
            # Need Pos, Q, Vel. Drop Aug.
            return X_in[:, :idx_vel_end]
        elif mode == 'reduction':
            # Need Q, Vel. Drop Pos and Aug.
            # Slice Q..Vel
            return X_in[:, idx_q_start:idx_vel_end]
        return X_in

    # 4. Grid Search Setup
    combinations = get_param_combinations(SVR_PARAM_RANGES, feature_modes_to_test)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n--- Phase 1: Grid Search CV ({len(combinations)} configs) ---")
    print(f"Train/Val Split: 5 Folds")

    file_prefix = data_utils.get_filename_prefix(args.train_csv, mode_label)
    gs_profile_name = f"{file_prefix}_gridsearch_resource_profile.png"

    results = []

    # --- PROFILE 1: GRID SEARCH ---
    with SystemProfiler(plot_output=gs_profile_name, csv_tag=f"{file_prefix}_gs", print_report=False):

        for idx, params in enumerate(combinations):
            # Prepare data for this mode
            mode = params['feature_mode']
            X_curr = get_X_for_mode(X_train_full, mode)

            fold_r2 = []
            fold_mse = []

            # Cross Validation
            for train_idx, val_idx in kf.split(X_curr):
                X_fold_train, X_fold_val = X_curr[train_idx], X_curr[val_idx]
                y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]

                # Scaling (Crucial for SVR)
                scaler_X = StandardScaler()
                scaler_y = StandardScaler()

                X_fold_train_s = scaler_X.fit_transform(X_fold_train)
                y_fold_train_s = scaler_y.fit_transform(y_fold_train)
                X_fold_val_s = scaler_X.transform(X_fold_val)
                # y_val not scaled for scoring, or inverse transform prediction

                # Model
                svr_params = {k: v for k, v in params.items() if k != 'feature_mode'}
                # SVR does not support multi-output natively in sklearn < 0.24 cleanly wrapped
                # But sklearn MultiOutputRegressor can be used, or we just fit one SVR per output dimension.
                # However, standard SVR fits 1D y.
                # Strategy: Flatten y? No.
                # Strategy: Use MultiOutputRegressor wrapper.
                from sklearn.multioutput import MultiOutputRegressor

                regr = MultiOutputRegressor(SVR(**svr_params))
                regr.fit(X_fold_train_s, y_fold_train_s)

                # Predict
                y_pred_s = regr.predict(X_fold_val_s)
                y_pred = scaler_y.inverse_transform(y_pred_s)

                fold_r2.append(r2_score(y_fold_val, y_pred))
                fold_mse.append(mean_squared_error(y_fold_val, y_pred))

            # Aggregate
            mean_r2 = np.mean(fold_r2)
            results.append({
                **params,
                'mean_r2': mean_r2,
                'std_r2': np.std(fold_r2),
                'mean_mse': np.mean(fold_mse),
                'std_mse': np.std(fold_mse)
            })

            print(f"[{idx+1}/{len(combinations)}] Mode={mode[:5]} Kernel={params['kernel']} C={params['C']} -> R2={mean_r2:.4f}")

    # 5. Save Grid Search Results
    results_csv = f"{file_prefix}_svr_grid_search_results.csv"
    results_df = plot_utils.save_results_csv(results, results_csv)

    # 6. Select Best Model
    best_row = results_df.loc[results_df['mean_r2'].idxmax()]
    print("\n" + "="*50)
    print(f"BEST CONFIGURATION (R2: {best_row['mean_r2']:.4f})")
    print(f"Feature Mode: {best_row['feature_mode']}")
    print(f"Kernel: {best_row['kernel']}, C: {best_row['C']}, Gamma: {best_row['gamma']}, Eps: {best_row['epsilon']}")
    if best_row['kernel'] == 'poly': print(f"Degree: {best_row['degree']}")
    print("="*50 + "\n")

    # 7. Plots (Top 8)
    # Filter columns for label
    # Create a 'label' column for the plot
    results_df['label'] = results_df.apply(lambda r: f"{r['feature_mode'][:4]}-{r['kernel']}-C{r['C']}", axis=1)

    # We cheat 'plot_grid_search_results' by treating 'label' as the x_axis if we want a bar chart
    # But plot_utils uses line plots. Let's use plot_utils generic structure or create a custom one here?
    # The requirement: "add a plot of the best 8 combinations' MSE and R2"
    # We can sort and take top 8, then plot.

    top_8 = results_df.sort_values('mean_r2', ascending=False).head(8)
    # We will generate a bar chart for these 8
    import matplotlib.pyplot as plt
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('ggplot')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    x_labels = top_8.apply(lambda r: f"{r['feature_mode'][:3]}/{r['kernel']}/C{r['C']}", axis=1)
    x_pos = np.arange(len(top_8))

    # R2 Plot
    ax1.bar(x_pos, top_8['mean_r2'], yerr=top_8['std_r2'], capsize=5, color="#4c72b0", alpha=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.set_title("Top 8 Models - Mean R2 Score")
    ax1.set_ylim(bottom=max(0, top_8['mean_r2'].min() - 0.1))

    # MSE Plot
    ax2.bar(x_pos, top_8['mean_mse'], yerr=top_8['std_mse'], capsize=5, color="#c44e52", alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.set_title("Top 8 Models - Mean MSE")

    plt.tight_layout()
    plt.savefig(f"{file_prefix}_top8_models.png")
    plt.close()
    print(f"Saved Top 8 Comparison plot.")

    # 8. Final Retraining
    print("\n--- Phase 2: Final Training on FULL Train Set ---")

    best_mode = best_row['feature_mode']
    X_train_final = get_X_for_mode(X_train_full, best_mode)
    X_test_final = get_X_for_mode(X_test_full, best_mode)

    final_profile_name = f"{file_prefix}_final_training_resource_profile.png"

    # --- PROFILE 2: FINAL TRAINING ---
    with SystemProfiler(plot_output=final_profile_name, csv_tag=f"{file_prefix}_final", print_report=True):

        # Scale
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_s = scaler_X.fit_transform(X_train_final)
        y_train_s = scaler_y.fit_transform(y_train)
        X_test_s = scaler_X.transform(X_test_final)

        # Build Best Model
        from sklearn.multioutput import MultiOutputRegressor

        svr_params = {
            'kernel': best_row['kernel'],
            'gamma': best_row['gamma'],
            'epsilon': best_row['epsilon'],
            'C': best_row['C']
        }
        if best_row['kernel'] == 'poly':
            svr_params['degree'] = int(best_row['degree'])

        final_model = MultiOutputRegressor(SVR(**svr_params))
        final_model.fit(X_train_s, y_train_s)

        # Predict on Test (Validation)
        y_pred_s = final_model.predict(X_test_s)
        y_pred = scaler_y.inverse_transform(y_pred_s)

        # Score
        final_r2 = r2_score(y_test, y_pred)
        final_mse = mean_squared_error(y_test, y_pred)

        print(f"Final Validation R2: {final_r2:.4f}")
        print(f"Final Validation MSE: {final_mse:.6f}")

    # 9. Final Scatter Plot
    plot_title = f"SVR Best ({best_mode}, {best_row['kernel']})\nVal R2: {final_r2:.3f}"
    plot_utils.plot_scatter(
        y_test, y_pred, plot_title,
        f"{file_prefix}_svr_best_val_scatter.png",
        label_text="Validation Set"
    )

if __name__ == "__main__":
    main()
