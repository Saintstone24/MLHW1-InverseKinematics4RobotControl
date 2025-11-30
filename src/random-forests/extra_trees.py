#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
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
    Augment features with Sin/Cos.
    """
    df = X_df.copy()
    joint_cols = [c for c in df.columns if c.startswith('q')]
    for col in joint_cols:
        df[f'sin_{col}'] = np.sin(df[col])
        df[f'cos_{col}'] = np.cos(df[col])
    return df

def run_cv_experiment(model, X, y, label):
    """
    Runs 5-Fold CV for a given model.
    """
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {'r2': 'r2', 'neg_mse': 'neg_mean_squared_error'}

    tag = label.lower().replace(" ", "_")

    # Profile the training
    with SystemProfiler(print_report=False, csv_tag=tag):
        scores = cross_validate(model, X, y, cv=kf, scoring=scoring, n_jobs=-1)

    mean_r2 = np.mean(scores['test_r2'])
    std_r2 = np.std(scores['test_r2'])

    mean_mse = -np.mean(scores['test_neg_mse'])
    std_mse = np.std(scores['test_neg_mse'])

    return mean_r2, std_r2, mean_mse, std_mse

def plot_comparison(results):
    models = list(results.keys())

    r2_means = [results[m]['r2_mean'] for m in models]
    r2_stds = [results[m]['r2_std'] for m in models]
    mse_means = [results[m]['mse_mean'] for m in models]
    mse_stds = [results[m]['mse_std'] for m in models]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.35

    # R2 Bars
    bars1 = ax1.bar(x - width/2, r2_means, width, yerr=r2_stds, label='R2 Score', color='teal', capsize=5)
    ax1.set_ylabel('R2 Score (Higher is better)', color='teal')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.tick_params(axis='y', labelcolor='teal')
    ax1.set_ylim(0, 1.05)

    # MSE Bars
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, mse_means, width, yerr=mse_stds, label='MSE', color='salmon', capsize=5)
    ax2.set_ylabel('MSE (Lower is better)', color='salmon')
    ax2.tick_params(axis='y', labelcolor='salmon')

    # Labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width()/2, height),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.title('Random Forest vs Extra Trees (100 Estimators)')
    fig.tight_layout()
    plt.savefig('trees_comparison.png')
    plt.show()

def main():
    if len(sys.argv) != 3:
        print("Usage: python sklearn_trees_comparison.py <train_file.csv> <test_file.csv>")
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

    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    results = {}

    # --- Model 1: Random Forest (The Baseline) ---
    print("\n--- Testing Random Forest ---")
    rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    r2, r2_std, mse, mse_std = run_cv_experiment(rf, X_scaled, y, "Random Forest")
    results['Random Forest'] = {'r2_mean': r2, 'r2_std': r2_std, 'mse_mean': mse, 'mse_std': mse_std}
    print(f"Random Forest R2: {r2:.4f}")

    # --- Model 2: Extra Trees (The Challenger) ---
    print("\n--- Testing Extra Trees ---")
    et = ExtraTreesRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    r2, r2_std, mse, mse_std = run_cv_experiment(et, X_scaled, y, "Extra Trees")
    results['Extra Trees'] = {'r2_mean': r2, 'r2_std': r2_std, 'mse_mean': mse, 'mse_std': mse_std}
    print(f"Extra Trees R2:   {r2:.4f}")

    plot_comparison(results)

if __name__ == "__main__":
    main()
