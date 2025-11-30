#!/usr/bin/env python3

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from mpl_toolkits.mplot3d import Axes3D

# Set plotting style globally for any script importing this
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('ggplot')

# ==========================================
# 1. Generic Utils (From User)
# ==========================================

def save_results_csv(results_list, filename):
    df = pd.DataFrame(results_list)
    df.to_csv(filename, index=False)
    print(f"Results saved to: {filename}")
    return df

def plot_grid_search_results(results_df, x_col, metric_name, filename, group_col=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4c72b0", "#c44e52", "#55a868", "#8172b3", "#ccb974"]

    if group_col:
        groups = results_df[group_col].unique()
        for idx, group in enumerate(groups):
            subset = results_df[results_df[group_col] == group]
            if subset.empty: continue
            y_err = subset[f'std_{metric_name}'] if f'std_{metric_name}' in subset.columns else None
            color = colors[idx % len(colors)]
            ax.errorbar(subset[x_col], subset[f'mean_{metric_name}'], yerr=y_err,
                        label=f'{group}', marker='o', markersize=6, linewidth=2, capsize=5, color=color, alpha=0.9)
        ax.legend(frameon=True, facecolor='white', framealpha=0.9, fancybox=True)
    else:
        y_err = results_df[f'std_{metric_name}'] if f'std_{metric_name}' in results_df.columns else None
        ax.errorbar(results_df[x_col], results_df[f'mean_{metric_name}'], yerr=y_err,
                    marker='o', markersize=6, linewidth=2, capsize=5, color="#4c72b0")

    ax.set_title(f'Grid Search: {metric_name.upper()} vs {x_col.upper()}', fontsize=12, fontweight='bold')
    ax.set_xlabel(x_col.capitalize(), fontsize=10, fontweight='bold')
    ax.set_ylabel(f'Mean {metric_name.upper()}', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

def plot_scatter(y_true, y_pred, title, filename, label_text='Test Data'):
    fig, ax = plt.subplots(figsize=(8, 8))
    color_points = "#4c72b0"
    color_line = "#c44e52"
    ax.scatter(y_true.flatten(), y_pred.flatten(), alpha=0.6, s=15, label=label_text, color=color_points, edgecolors='none')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle='--', linewidth=2, color=color_line, label='Ideal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Real Values', fontsize=10, fontweight='bold')
    ax.set_ylabel('Predicted Values', fontsize=10, fontweight='bold')
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

def plot_top8_performance(top_8_df, filename):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    labels = []
    for _, row in top_8_df.iterrows():
        fm = row['feature_mode'][:3]
        lbl = f"{fm}|L{row['layers']}|U{row['units']}|{row['activation']}"
        if row.get('dropout'): lbl += f"|D{row['dropout']}"
        labels.append(lbl)
    x_pos = np.arange(len(labels))

    ax1.bar(x_pos, top_8_df['mean_r2'], yerr=top_8_df['std_r2'], capsize=5, color="#4c72b0", alpha=0.9)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.set_ylabel('R2 Score', fontweight='bold')
    ax1.set_title("Top 8 Models - Mean R2 Score (CV)", fontweight='bold')
    ax1.grid(True, axis='y', alpha=0.3)

    ax2.bar(x_pos, top_8_df['mean_mse'], yerr=top_8_df['std_mse'], capsize=5, color="#c44e52", alpha=0.9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.set_ylabel('MSE Loss', fontweight='bold')
    ax2.set_title("Top 8 Models - Mean MSE Loss (CV)", fontweight='bold')
    ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

def plot_top8_loss_curves(loss_histories, labels, filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap('tab10')
    for i, (loss, label) in enumerate(zip(loss_histories, labels)):
        epochs = range(1, len(loss) + 1)
        ax.plot(epochs, loss, label=label, linewidth=2, alpha=0.8, color=cmap(i % 10))
    ax.set_title('Validation Loss Curves (Top 8 Models)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=10, fontweight='bold')
    ax.set_ylabel('Mean Validation MSE', fontsize=10, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

def plot_error_distribution(y_true, y_pred, filename):
    errors = y_true - y_pred
    error_norms = np.linalg.norm(errors, axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.hist(error_norms, bins=50, color="#4c72b0", edgecolor='white', alpha=0.8)
    ax1.set_title("Error Norm Frequency Distribution", fontweight='bold')
    ax1.set_xlabel("Error Norm ||dq_real - dq_pred||")
    ax1.set_ylabel("Count")
    ax2.boxplot(error_norms, vert=True, patch_artist=True,
                boxprops=dict(facecolor="#c44e52", color="#c44e52", alpha=0.6),
                medianprops=dict(color="black"))
    ax2.set_title("Error Norm Statistics", fontweight='bold')
    ax2.set_ylabel("Error Norm")
    ax2.set_xticklabels(['Test Set'])
    plt.suptitle("Prediction Error Analysis", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

# ==========================================
# 2. Specific IK Plots (For MoE Project)
# ==========================================

def plot_global_results(mse, r2, save_path='global_results.png'):
    metrics = ['MSE', 'R2 Score']
    values = [mse, r2]
    plt.figure(figsize=(8, 6))
    bars = plt.bar(metrics, values, color=['#4c72b0', '#55a868'])
    plt.title('Global Model Performance', fontweight='bold')
    plt.ylabel('Value', fontweight='bold')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval, 5), va='bottom', ha='center')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Global plot saved to {save_path}")

def plot_partition_results(results_dict, save_path='partition_results.png'):
    masks = sorted(list(results_dict.keys()))
    mses = [results_dict[m]['mse'] for m in masks]
    r2s = [results_dict[m]['r2'] for m in masks]
    x = np.arange(len(masks))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(x - width/2, mses, width, label='MSE', color='#c44e52', alpha=0.9)
    ax1.set_xlabel('Bitmask Partition', fontweight='bold')
    ax1.set_ylabel('Mean Squared Error', color='#c44e52', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#c44e52')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, r2s, width, label='R2 Score', color='#55a868', alpha=0.9)
    ax2.set_ylabel('R2 Score', color='#55a868', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#55a868')
    ax2.set_ylim(0, 1.05)
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    plt.title('Performance by Joint Space Partition', fontweight='bold')
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Partition plot saved to {save_path}")

def plot_cv_results(cv_results):
    masks = sorted(list(cv_results.keys()))
    mse_means = [cv_results[m]['mse_mean'] for m in masks]
    r2_means = [cv_results[m]['r2_mean'] for m in masks]
    cart_means = [cv_results[m]['cart_mse_mean'] for m in masks]
    x = np.arange(len(masks))
    width = 0.25
    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax1.bar(x - width, mse_means, width, label='Joint MSE', color='#c44e52', alpha=0.8)
    ax1.set_xlabel('Partition Mask', fontweight='bold')
    ax1.set_ylabel('Mean Squared Error', color='black', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)
    ax1.bar(x, cart_means, width, label='Cartesian MSE (Physics)', color='#8172b3', alpha=0.8)
    ax2 = ax1.twinx()
    ax2.bar(x + width, r2_means, width, label='Joint R2 Score', color='#55a868', alpha=0.8)
    ax2.set_ylabel('R2 Score', color='#55a868', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#55a868')
    ax2.set_ylim(0, 1.05)
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')
    plt.title(f'Cross-Validation: Joint vs Cartesian Performance', fontweight='bold')
    plt.tight_layout()
    plt.savefig('cv_results_with_cartesian.png', dpi=150)
    print("Saved results plot to 'cv_results_with_cartesian.png'")

def plot_scatter_analysis(dq_pred, dq_target, dx_achieved, dx_target, save_path='scatter_analysis.png'):
    dq_pred_norm = np.linalg.norm(dq_pred, axis=1)
    dq_target_norm = np.linalg.norm(dq_target, axis=1)
    dx_achieved_norm = np.linalg.norm(dx_achieved, axis=1)
    dx_target_norm = np.linalg.norm(dx_target, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    ax1.scatter(dq_target_norm, dq_pred_norm, alpha=0.3, s=15, color='#4c72b0', label='Samples')
    min_val = min(dq_target_norm.min(), dq_pred_norm.min())
    max_val = max(dq_target_norm.max(), dq_pred_norm.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
    ax1.set_title('Joint Displacement Norms (Model vs Dataset)', fontweight='bold')
    ax1.set_xlabel('Dataset ||dq|| (rad)', fontweight='bold')
    ax1.set_ylabel('Predicted ||dq|| (rad)', fontweight='bold')
    ax1.legend()
    ax1.grid(True)

    ax2.scatter(dx_target_norm, dx_achieved_norm, alpha=0.3, s=15, color='#8172b3', label='Samples')
    min_val_x = min(dx_target_norm.min(), dx_achieved_norm.min())
    max_val_x = max(dx_target_norm.max(), dx_achieved_norm.max())
    ax2.plot([min_val_x, max_val_x], [min_val_x, max_val_x], 'r--', lw=2, label='Ideal')
    ax2.set_title('Cartesian Displacement Norms (Achieved vs Target)', fontweight='bold')
    ax2.set_xlabel('Target ||dx|| (m)', fontweight='bold')
    ax2.set_ylabel('Achieved ||dx|| (FK(q+dq)) (m)', fontweight='bold')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Scatter analysis saved to {save_path}")

def plot_trajectory_comparison(target_pos, achieved_pos, save_path='trajectory_comparison.png'):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    tx, ty, tz = target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]
    ax_vals, ay, az = achieved_pos[:, 0], achieved_pos[:, 1], achieved_pos[:, 2]

    ax.plot(tx, ty, tz, label='Target Trajectory', color='royalblue', linestyle='--', linewidth=2, alpha=0.8)
    ax.plot(ax_vals, ay, az, label='Achieved Trajectory', color='crimson', linewidth=2, alpha=0.9)
    ax.scatter(tx[0], ty[0], tz[0], color='green', marker='o', s=100, label='Start Point', edgecolors='black')
    ax.scatter(tx[-1], ty[-1], tz[-1], color='black', marker='X', s=100, label='End Point')

    ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z Position (m)', fontsize=12, fontweight='bold')
    ax.set_title('Trajectory Comparison: Target vs Achieved', fontsize=14, pad=20, fontweight='bold')
    ax.legend(loc='best')

    # Helper for equal axis aspect ratio
    def set_axes_equal(ax):
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()
        x_range = abs(x_limits[1] - x_limits[0])
        x_middle = np.mean(x_limits)
        y_range = abs(y_limits[1] - y_limits[0])
        y_middle = np.mean(y_limits)
        z_range = abs(z_limits[1] - z_limits[0])
        z_middle = np.mean(z_limits)
        plot_radius = 0.5 * max([x_range, y_range, z_range])
        ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
        ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
        ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

    set_axes_equal(ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Trajectory comparison plot saved to {save_path}")

def plot_learning_curve_with_std(train_mean, train_std, val_mean, val_std, filename="cv_learning_curve.png"):
    """
    Plots training and validation loss curves with shaded standard deviation regions.
    Expects 1D numpy arrays for means and stds (length = n_epochs).
    """
    epochs = range(1, len(train_mean) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot Training
    ax.plot(epochs, train_mean, label='Training Mean', color='#4c72b0', linewidth=2)
    ax.fill_between(epochs,
                    train_mean - train_std,
                    train_mean + train_std,
                    color='#4c72b0', alpha=0.15, label='Train Std Dev')

    # Plot Validation
    ax.plot(epochs, val_mean, label='Validation Mean', color='#c44e52', linewidth=2)
    ax.fill_between(epochs,
                    val_mean - val_std,
                    val_mean + val_std,
                    color='#c44e52', alpha=0.15, label='Val Std Dev')

    ax.set_title('Cross-Validation Training Stability (Loss over Epochs)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs', fontweight='bold')
    ax.set_ylabel('Loss (MSE)', fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved stability plot: {filename}")
