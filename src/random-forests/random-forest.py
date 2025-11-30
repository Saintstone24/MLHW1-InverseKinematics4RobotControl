#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import r2_score, mean_squared_error

# Import the profiler
try:
    from profiling_tool_v3 import SystemProfiler
except ImportError:
    print("Error: profiling_tool_v3.py not found.")
    sys.exit(1)

def add_physics_features(X_df):
    """
    Augment features with Sin/Cos to help Trees understand rotation.
    """
    df = X_df.copy()
    joint_cols = [c for c in df.columns if c.startswith('q')]
    for col in joint_cols:
        df[f'sin_{col}'] = np.sin(df[col])
        df[f'cos_{col}'] = np.cos(df[col])
    return df

def run_rf_experiment(X, y, n_estimators):
    """
    Runs 5-Fold CV for a specific number of trees.
    """
    # RandomForestRegressor supports Multi-Output natively (no wrapper needed)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None, # Allow trees to grow deep (RF relies on averaging to fix overfitting)
        n_jobs=-1,      # Use all CPU cores
        random_state=42
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {'r2': 'r2', 'neg_mse': 'neg_mean_squared_error'}

    tag = f"rf_{n_estimators}"

    # Profile the training
    with SystemProfiler(print_report=False, csv_tag=tag):
        scores = cross_validate(model, X, y, cv=kf, scoring=scoring, n_jobs=-1)

    mean_r2 = np.mean(scores['test_r2'])
    std_r2 = np.std(scores['test_r2'])

    mean_mse = -np.mean(scores['test_neg_mse'])
    std_mse = np.std(scores['test_neg_mse'])

    return mean_r2, std_r2, mean_mse, std_mse

def plot_rf_summary(results):
    n_values = sorted(results.keys())

    r2_means = [results[n]['r2_mean'] for n in n_values]
    r2_stds = [results[n]['r2_std'] for n in n_values]
    mse_means = [results[n]['mse_mean'] for n in n_values]
    mse_stds = [results[n]['mse_std'] for n in n_values]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(n_values))
    width = 0.35

    # R2 Bars
    bars1 = ax1.bar(x - width/2, r2_means, width, yerr=r2_stds, label='R2 Score', color='forestgreen', capsize=5)
    ax1.set_xlabel('Number of Trees')
    ax1.set_ylabel('R2 Score', color='forestgreen')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in n_values])
    ax1.tick_params(axis='y', labelcolor='forestgreen')
    ax1.set_ylim(0, 1.05)

    # MSE Bars
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, mse_means, width, yerr=mse_stds, label='MSE', color='orange', capsize=5)
    ax2.set_ylabel('MSE (Lower is better)', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')

    # Labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.title('Random Forest Performance (with Physics Features)')
    fig.tight_layout()
    plt.savefig('random_forest_summary.png')
    plt.show()

def main():
    if len(sys.argv) != 3:
        print("Usage: python sklearn_random_forest.py <train_file.csv> <test_file.csv>")
        sys.exit(1)

    train_file = sys.argv[1]

    try:
        df_train = pd.read_csv(train_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        sys.exit(1)

    target_cols = ['dq1', 'dq2', 'dq3']
    feats_raw = ['x', 'y', 'q1', 'q2', 'q3', 'dx', 'dy']

    # Feature Engineering
    X_train_df = add_physics_features(df_train[feats_raw])
    X = X_train_df.values
    y = df_train[target_cols].values

    # RF is scale-invariant, but scaling doesn't hurt and keeps consistent with other tests
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    # We test significantly higher counts because trees are cheap
    tree_counts = [10, 50, 100, 150, 200, 300]
    results = {}

    print("\n--- Random Forest Experiment ---")

    for n in tree_counts:
        print(f"Testing n_estimators={n}...", end=" ", flush=True)
        r2, r2_std, mse, mse_std = run_rf_experiment(X_scaled, y, n)
        results[n] = {'r2_mean': r2, 'r2_std': r2_std, 'mse_mean': mse, 'mse_std': mse_std}
        print(f"Done. R2={r2:.4f}")

    plot_rf_summary(results)

if __name__ == "__main__":
    main()
