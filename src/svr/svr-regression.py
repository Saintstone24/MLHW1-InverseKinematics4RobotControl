#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Import the profiler
try:
    from profiling_tool_v3 import SystemProfiler
except ImportError:
    print("Error: profiling_tool_v3.py not found. Please ensure it is in the same directory.")
    sys.exit(1)

def run_svr_grid_search(X_train, y_train, X_test, y_test, label_prefix):
    """
    Runs GridSearchCV for SVR with MultiOutputRegressor.
    Profiles the execution and returns the grid results.
    """
    # 1. Scale Data (Critical for SVR)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Scale Targets as well for SVR convergence speed (optional but recommended)
    # We will inverse transform predictions later for MSE calculation
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)

    # 2. Define Grid
    # Note: 'estimator__' prefix is needed because SVR is wrapped in MultiOutputRegressor
    param_grid = [
        # Config 1: RBF and Linear (Degree ignored)
        {
            'estimator__kernel': ['rbf', 'linear'],
            'estimator__C': [0.1, 1, 10, 100],
            'estimator__epsilon': [0.01, 0.1],
        },
        # Config 2: Polynomial (Requires degree)
        {
            'estimator__kernel': ['poly'],
            'estimator__degree': [2, 3],
            'estimator__C': [0.1, 1, 10],
            'estimator__epsilon': [0.01, 0.1],
        }
    ]

    # 3. Setup Model and Grid Search
    svr = MultiOutputRegressor(SVR())

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=svr,
        param_grid=param_grid,
        cv=kf,
        scoring='r2',
        n_jobs=-1, # Parallelize
        verbose=1,
        return_train_score=False
    )

    # 4. Run Fit with Profiler
    print(f"  -> Starting Grid Search for {label_prefix}...")
    profile_filename = f"profile_svr_{label_prefix.lower().replace(' ', '_')}.png"

    with SystemProfiler(plot_output=profile_filename, print_report=True, csv_tag=f"svr_{label_prefix}"):
        grid_search.fit(X_train_scaled, y_train_scaled)

    # 5. Evaluate Best Model on Test Set
    best_model = grid_search.best_estimator_

    # Predict and Inverse Scale
    y_pred_scaled = best_model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)

    test_mse = mean_squared_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    print(f"\n  [{label_prefix}] Best Params: {grid_search.best_params_}")
    print(f"  [{label_prefix}] Test R2: {test_r2:.4f}, Test MSE: {test_mse:.6f}")

    return grid_search.cv_results_, grid_search.best_params_

def plot_svr_results(cv_results, title, ax):
    """
    Plots R2 score vs C parameter, grouped by Kernel.
    Handles the complexities of the cv_results_ dictionary.
    """
    results_df = pd.DataFrame(cv_results)

    # Extract columns of interest
    # Fill NaN degrees (for linear/rbf) with 0 for cleaner grouping
    results_df['param_estimator__degree'] = results_df['param_estimator__degree'].fillna(0)

    # Filter for epsilon = 0.1 (plotting just one epsilon to keep graph readable)
    # You could create subplots for different epsilons if needed
    subset = results_df[results_df['param_estimator__epsilon'] == 0.1]

    # Group by Kernel and Degree
    groups = subset.groupby(['param_estimator__kernel', 'param_estimator__degree'])

    for (kernel, degree), group in groups:
        # Sort by C for line plotting
        group = group.sort_values('param_estimator__C')

        c_values = group['param_estimator__C'].astype(float)
        mean_scores = group['mean_test_score']
        std_scores = group['std_test_score']

        label = f"{kernel}"
        if kernel == 'poly':
            label += f" (deg={int(degree)})"

        # Plot
        line, = ax.plot(c_values, mean_scores, marker='o', label=label)
        ax.fill_between(c_values, mean_scores - std_scores, mean_scores + std_scores, alpha=0.15, color=line.get_color())

    ax.set_xscale('log')
    ax.set_title(title)
    ax.set_xlabel('Regularization Factor C (Log Scale)')
    ax.set_ylabel('Mean CV R2 Score')
    ax.legend()
    ax.grid(True, which="both", ls="-", alpha=0.5)

def main():
    if len(sys.argv) != 3:
        print("Usage: python svr_robot_control.py <train_file.csv> <test_file.csv>")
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

    # --- Experiment 1: Full Features ---
    feats_full = ['x', 'y', 'q1', 'q2', 'q3', 'dx', 'dy']
    print(f"\n=== Experiment 1: Full Features {feats_full} ===")

    X_train_full = df_train[feats_full].values
    X_test_full = df_test[feats_full].values

    results_full, best_full = run_svr_grid_search(X_train_full, y_train, X_test_full, y_test, "Full Features")

    # --- Experiment 2: Reduced Features ---
    feats_no_xy = ['q1', 'q2', 'q3', 'dx', 'dy']
    print(f"\n=== Experiment 2: Reduced Features {feats_no_xy} ===")

    X_train_no_xy = df_train[feats_no_xy].values
    X_test_no_xy = df_test[feats_no_xy].values

    results_no_xy, best_no_xy = run_svr_grid_search(X_train_no_xy, y_train, X_test_no_xy, y_test, "Reduced Features")

    # --- Plotting Results ---
    print("\nGenerating Comparison Plots...")
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    plot_svr_results(results_full, "Full Features: R2 vs C (epsilon=0.1)", axs[0])
    plot_svr_results(results_no_xy, "Reduced Features: R2 vs C (epsilon=0.1)", axs[1])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
