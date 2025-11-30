#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('ggplot')

# ==========================================
#        Helper: Model Description
# ==========================================

def add_model_description(ax, config):
    """
    Adds a text box to the plot describing the model configuration.
    Formats small numbers in scientific notation.
    """
    if not config:
        return

    # Filter out long entries to keep box small
    desc_lines = ["Config:"]
    for k, v in config.items():
        val_str = str(v)

        # Smart formatting for floats
        if isinstance(v, (float, np.floating)):
            # Use scientific notation for very small or very large numbers
            if (abs(v) < 1e-3 and v != 0) or abs(v) > 1e4:
                val_str = f"{v:.2e}"
            else:
                val_str = f"{v:.4f}"

        # Skip if too long (e.g., file paths)
        if len(val_str) > 25:
            continue

        desc_lines.append(f"{k}: {val_str}")

    desc_text = "\n".join(desc_lines)

    # Place text box in bottom right
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    ax.text(0.95, 0.05, desc_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', horizontalalignment='right', bbox=props)

# ==========================================
#            Standard Plots
# ==========================================

def plot_learning_curve_with_std(train_mean, train_std, val_mean, val_std, filename="loss_curve.png", config=None):
    epochs = range(1, len(train_mean) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Train
    ax.plot(epochs, train_mean, label='Training Loss', color='#4c72b0')
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, color='#4c72b0', alpha=0.15)

    # Val
    ax.plot(epochs, val_mean, label='Validation Loss', color='#c44e52')
    ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, color='#c44e52', alpha=0.15)

    ax.set_title('Training Stability Analysis', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss (MSE)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if config:
        add_model_description(ax, config)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved plot: {filename}")

def plot_scatter_analysis(dq_pred, dq_real, dx_pred, dx_real, save_path, config=None):
    """
    Generates a 1x2 plot comparing Joint Space and Cartesian Space performance.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Joint Space Scatter
    ax1.scatter(dq_real.flatten(), dq_pred.flatten(), alpha=0.5, s=10, color='#4c72b0')
    min_val = min(dq_real.min(), dq_pred.min())
    max_val = max(dq_real.max(), dq_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal')

    ax1.set_title("Joint Space: Target vs Predicted", fontweight='bold')
    ax1.set_xlabel("Target dq (rad)")
    ax1.set_ylabel("Predicted dq (rad)")
    ax1.grid(True, alpha=0.3)

    # 2. Cartesian Space Scatter
    ax2.scatter(dx_real.flatten(), dx_pred.flatten(), alpha=0.5, s=10, color='#55a868')
    min_c = min(dx_real.min(), dx_pred.min())
    max_c = max(dx_real.max(), dx_pred.max())
    ax2.plot([min_c, max_c], [min_c, max_c], 'r--', label='Ideal')

    ax2.set_title("Cartesian Space: Target vs Achieved", fontweight='bold')
    ax2.set_xlabel("Target dx (m)")
    ax2.set_ylabel("Achieved dx (m)")
    ax2.grid(True, alpha=0.3)

    if config:
        add_model_description(ax2, config)

    plt.suptitle("Model Performance Analysis", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved scatter analysis: {save_path}")

# ==========================================
#            MoE Specific Plots
# ==========================================

def plot_global_results(mse, r2, save_path='global_results.png'):
    metrics = ['MSE', 'R2 Score']
    values = [mse, r2]
    plt.figure(figsize=(8, 6))
    bars = plt.bar(metrics, values, color=['#4c72b0', '#55a868'])
    plt.title('Global Model Performance', fontweight='bold')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:.4f}", va='bottom', ha='center')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Global plot saved: {save_path}")

def plot_partition_results(results_dict, save_path='partition_results.png'):
    masks = sorted(list(results_dict.keys()))
    mses = [results_dict[m]['mse'] for m in masks]
    r2s = [results_dict[m]['r2'] for m in masks]

    x = np.arange(len(masks))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.bar(x - width/2, mses, width, label='MSE', color='#c44e52')
    ax1.set_xlabel('Partition Mask')
    ax1.set_ylabel('MSE', color='#c44e52')
    ax1.tick_params(axis='y', labelcolor='#c44e52')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)

    ax2 = ax1.twinx()
    ax2.bar(x + width/2, r2s, width, label='R2', color='#55a868')
    ax2.set_ylabel('R2 Score', color='#55a868')
    ax2.tick_params(axis='y', labelcolor='#55a868')
    ax2.set_ylim(0, 1.05)

    plt.title('Performance by Partition', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Partition plot saved: {save_path}")

def plot_cv_results(cv_results, save_path='cv_results.png'):
    masks = sorted(list(cv_results.keys()))
    mse_means = [cv_results[m]['mse_mean'] for m in masks]
    r2_means = [cv_results[m]['r2_mean'] for m in masks]
    cart_means = [cv_results[m]['cart_mse_mean'] for m in masks]

    x = np.arange(len(masks))
    width = 0.25
    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.bar(x - width, mse_means, width, label='Joint MSE', color='#c44e52', alpha=0.8)
    ax1.bar(x, cart_means, width, label='Cartesian MSE', color='#8172b3', alpha=0.8)
    ax1.set_ylabel('MSE', color='black')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)

    ax2 = ax1.twinx()
    ax2.bar(x + width, r2_means, width, label='R2', color='#55a868', alpha=0.8)
    ax2.set_ylabel('R2 Score', color='#55a868')
    ax2.set_ylim(0, 1.05)

    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc='upper left')

    plt.title('Cross-Validation Performance by Partition', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"CV plot saved: {save_path}")

def save_results_csv(results_list, filename):
    import pandas as pd
    df = pd.DataFrame(results_list)
    df.to_csv(filename, index=False)
    print(f"Results saved to: {filename}")
    return df
