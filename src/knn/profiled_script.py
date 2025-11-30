#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold

# Import the profiler
try:
    from profiling_tool_v3 import SystemProfiler
except ImportError:
    print("Error: profiling_tool_v3.py not found. Please ensure it is in the same directory.")
    sys.exit(1)

def perform_grid_search(X_train, y_train, X_test, y_test, label_prefix):
    """
    Runs grid search for K=1..30 and weights=['uniform', 'distance'] using 5-Fold Cross-Validation.
    Returns a history dict (means/stds) and best params.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    k_values = range(1, 31)
    weight_options = ['uniform', 'distance']

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    history = {
        'uniform': {'mse_mean': [], 'mse_std': [], 'r2_mean': [], 'r2_std': []},
        'distance': {'mse_mean': [], 'mse_std': [], 'r2_mean': [], 'r2_std': []}
    }

    best_cv_r2 = -float('inf')
    best_config = None

    print(f"  -> Running 5-Fold CV grid search for: {label_prefix}...")

    for weight in weight_options:
        for k in k_values:
            knn = KNeighborsRegressor(n_neighbors=k, weights=weight)

            # Cross Validate for R2
            cv_r2 = cross_val_score(knn, X_train_scaled, y_train, cv=kf, scoring='r2')

            # Cross Validate for MSE (sklearn returns negative MSE)
            cv_neg_mse = cross_val_score(knn, X_train_scaled, y_train, cv=kf, scoring='neg_mean_squared_error')
            cv_mse = -cv_neg_mse

            # Store stats
            history[weight]['r2_mean'].append(cv_r2.mean())
            history[weight]['r2_std'].append(cv_r2.std())
            history[weight]['mse_mean'].append(cv_mse.mean())
            history[weight]['mse_std'].append(cv_mse.std())

            # Check if this is the best config based on Mean R2
            if cv_r2.mean() > best_cv_r2:
                best_cv_r2 = cv_r2.mean()

                # Evaluate on Test set for final reporting
                knn.fit(X_train_scaled, y_train)
                y_pred_test = knn.predict(X_test_scaled)
                test_mse = mean_squared_error(y_test, y_pred_test)
                test_r2 = r2_score(y_test, y_pred_test)

                best_config = {
                    'k': k,
                    'weights': weight,
                    'cv_mean_r2': best_cv_r2,
                    'cv_std_r2': cv_r2.std(),
                    'test_mse': test_mse,
                    'test_r2': test_r2,
                    'type': label_prefix
                }

    return history, best_config

def plot_with_std(ax, k_values, history, metric_key, ylabel, title):
    """Helper to plot lines with standard deviation shading."""
    colors = {'uniform': 'blue', 'distance': 'green'}
    styles = {'uniform': '-o', 'distance': '--x'}

    for weight in ['uniform', 'distance']:
        means = np.array(history[weight][f'{metric_key}_mean'])
        stds = np.array(history[weight][f'{metric_key}_std'])

        ax.plot(k_values, means, styles[weight], label=f'{weight.capitalize()}', color=colors[weight], alpha=0.8)
        ax.fill_between(k_values, means - stds, means + stds, color=colors[weight], alpha=0.15)

    ax.set_title(title)
    ax.set_xlabel('K Neighbors')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True)

def main():
    if len(sys.argv) != 3:
        print("Usage: python knn_robot_control.py <train_file.csv> <test_file.csv>")
        sys.exit(1)

    train_file = sys.argv[1]
    test_file = sys.argv[2]

    print(f"Loading data from {train_file} and {test_file}...")

    try:
        df_train = pd.read_csv(train_file, sep=',', header=0)
        df_test = pd.read_csv(test_file, sep=',', header=0)
    except Exception as e:
        print(f"Error loading files: {e}")
        sys.exit(1)

    target_cols = ['dq1', 'dq2', 'dq3']
    y_train = df_train[target_cols].values
    y_test = df_test[target_cols].values

    # Setup feature sets
    feats_full = ['x', 'y', 'q1', 'q2', 'q3', 'dx', 'dy']
    if not all(col in df_train.columns for col in feats_full):
        print(f"Error: CSV missing columns for full feature set.")
        sys.exit(1)

    feats_no_xy = ['q1', 'q2', 'q3', 'dx', 'dy']

    X_train_full = df_train[feats_full].values
    X_test_full = df_test[feats_full].values

    X_train_no_xy = df_train[feats_no_xy].values
    X_test_no_xy = df_test[feats_no_xy].values

    # --- PROFILING EXPERIMENT 1 ---
    print("\nStarting Profiling for Experiment 1 (Full Features)...")
    with SystemProfiler(
        plot_output="profile_full_features.png",
        print_report=True,
        csv_tag="knn_full_features"
    ):
        print(f"\n--- Experiment 1: Full Features {feats_full} ---")
        hist_full, best_full = perform_grid_search(X_train_full, y_train, X_test_full, y_test, "Full")

    # --- PROFILING EXPERIMENT 2 ---
    print("\nStarting Profiling for Experiment 2 (Reduced Features)...")
    with SystemProfiler(
        plot_output="profile_reduced_features.png",
        print_report=True,
        csv_tag="knn_reduced_features"
    ):
        print(f"\n--- Experiment 2: No X/Y Features {feats_no_xy} ---")
        hist_no_xy, best_no_xy = perform_grid_search(X_train_no_xy, y_train, X_test_no_xy, y_test, "No XY")

    # --- END PROFILING ---

    # Compare Bests
    print("\n--- Summary of Best Models (Selected by CV Mean R2) ---")
    print(f"Full Features: K={best_full['k']}, W={best_full['weights']}")
    print(f"   CV R2: {best_full['cv_mean_r2']:.4f} (+/- {best_full['cv_std_r2']:.4f})")
    print(f"   Test Set Performance -> R2: {best_full['test_r2']:.4f}, MSE: {best_full['test_mse']:.6f}")

    print(f"No X/Y Feats : K={best_no_xy['k']}, W={best_no_xy['weights']}")
    print(f"   CV R2: {best_no_xy['cv_mean_r2']:.4f} (+/- {best_no_xy['cv_std_r2']:.4f})")
    print(f"   Test Set Performance -> R2: {best_no_xy['test_r2']:.4f}, MSE: {best_no_xy['test_mse']:.6f}")

    # --- Plotting Grid Search Results ---
    k_values = range(1, 31)
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    # Row 1: Full Features
    plot_with_std(axs[0, 0], k_values, hist_full, 'mse', 'CV Mean MSE', 'Full Features: MSE (Lower is better)')
    plot_with_std(axs[0, 1], k_values, hist_full, 'r2', 'CV Mean R2', 'Full Features: R2 Score (Higher is better)')

    # Row 2: No X/Y Features
    plot_with_std(axs[1, 0], k_values, hist_no_xy, 'mse', 'CV Mean MSE', 'No X/Y: MSE (Lower is better)')
    plot_with_std(axs[1, 1], k_values, hist_no_xy, 'r2', 'CV Mean R2', 'No X/Y: R2 Score (Higher is better)')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
