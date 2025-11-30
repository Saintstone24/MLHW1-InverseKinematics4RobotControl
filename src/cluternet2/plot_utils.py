import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

def plot_global_results(mse, r2, save_path='global_results.png'):
    """
    Plots global MSE and R2 score (Bar chart).
    """
    metrics = ['MSE', 'R2 Score']
    values = [mse, r2]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(metrics, values, color=['skyblue', 'lightgreen'])

    plt.title('Global Model Performance')
    plt.ylabel('Value')

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval, 5), va='bottom', ha='center')

    plt.savefig(save_path)
    plt.close()
    print(f"Global plot saved to {save_path}")

def plot_partition_results(results_dict, save_path='partition_results.png'):
    """
    results_dict: { 'mask': {'mse': float, 'r2': float} }
    """
    masks = sorted(list(results_dict.keys()))
    mses = [results_dict[m]['mse'] for m in masks]
    r2s = [results_dict[m]['r2'] for m in masks]

    x = np.arange(len(masks))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot MSE on left y-axis
    rects1 = ax1.bar(x - width/2, mses, width, label='MSE', color='salmon')
    ax1.set_xlabel('Bitmask Partition')
    ax1.set_ylabel('Mean Squared Error', color='salmon')
    ax1.tick_params(axis='y', labelcolor='salmon')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)

    # Plot R2 on right y-axis
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width/2, r2s, width, label='R2 Score', color='teal')
    ax2.set_ylabel('R2 Score', color='teal')
    ax2.tick_params(axis='y', labelcolor='teal')
    ax2.set_ylim(0, 1.05)
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)

    plt.title('Performance by Joint Space Partition')
    fig.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Partition plot saved to {save_path}")

def plot_cv_results(cv_results):
    """
    Plots the mean and std of Joint MSE, Cartesian MSE, and Joint R2.
    cv_results: { mask: { 'mse_mean':..., 'r2_mean':..., 'cart_mse_mean':... } }
    """
    masks = sorted(list(cv_results.keys()))
    mse_means = [cv_results[m]['mse_mean'] for m in masks]
    r2_means = [cv_results[m]['r2_mean'] for m in masks]
    cart_means = [cv_results[m]['cart_mse_mean'] for m in masks]

    x = np.arange(len(masks))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(14, 7))

    # 1. Joint MSE
    ax1.bar(x - width, mse_means, width, label='Joint MSE', color='salmon', alpha=0.8)
    ax1.set_xlabel('Partition Mask')
    ax1.set_ylabel('Mean Squared Error', color='black')
    ax1.set_xticks(x)
    ax1.set_xticklabels(masks, rotation=45)

    # 2. Cartesian MSE (Physics Error)
    ax1.bar(x, cart_means, width, label='Cartesian MSE (Physics)', color='purple', alpha=0.8)

    # 3. R2 Score (Axis 2)
    ax2 = ax1.twinx()
    ax2.bar(x + width, r2_means, width, label='Joint R2 Score', color='teal', alpha=0.8)
    ax2.set_ylabel('R2 Score', color='teal')
    ax2.tick_params(axis='y', labelcolor='teal')
    ax2.set_ylim(0, 1.05)

    # Legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

    plt.title(f'Cross-Validation: Joint vs Cartesian Performance')
    plt.tight_layout()
    plt.savefig('cv_results_with_cartesian.png')
    print("Saved results plot to 'cv_results_with_cartesian.png'")

def plot_scatter_analysis(dq_pred, dq_target, dx_achieved, dx_target, save_path='scatter_analysis.png'):
    """
    Scatter Plot 1: Norm of dq_pred vs Norm of dq_target (Joint Space)
    Scatter Plot 2: Norm of dx_achieved vs Norm of dx_target (Cartesian Space)
    """
    # Calculate Norms (Euclidean distance)
    # axis=1 computes the norm for each sample vector
    dq_pred_norm = np.linalg.norm(dq_pred, axis=1)
    dq_target_norm = np.linalg.norm(dq_target, axis=1)

    dx_achieved_norm = np.linalg.norm(dx_achieved, axis=1)
    dx_target_norm = np.linalg.norm(dx_target, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # --- Plot 1: Joint Space Norms ---
    ax1.scatter(dq_target_norm, dq_pred_norm, alpha=0.3, s=10, color='blue', label='Samples')

    # Ideal line
    min_val = min(dq_target_norm.min(), dq_pred_norm.min())
    max_val = max(dq_target_norm.max(), dq_pred_norm.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')

    ax1.set_title('Joint Displacement Norms (Model vs Dataset)')
    ax1.set_xlabel('Dataset ||dq|| (rad)')
    ax1.set_ylabel('Predicted ||dq|| (rad)')
    ax1.legend()
    ax1.grid(True)

    # --- Plot 2: Cartesian Space Norms ---
    ax2.scatter(dx_target_norm, dx_achieved_norm, alpha=0.3, s=10, color='purple', label='Samples')

    # Ideal line
    min_val_x = min(dx_target_norm.min(), dx_achieved_norm.min())
    max_val_x = max(dx_target_norm.max(), dx_achieved_norm.max())
    ax2.plot([min_val_x, max_val_x], [min_val_x, max_val_x], 'r--', lw=2, label='Ideal')

    ax2.set_title('Cartesian Displacement Norms (Achieved vs Target)')
    ax2.set_xlabel('Target ||dx|| (m)')
    ax2.set_ylabel('Achieved ||dx|| (FK(q+dq)) (m)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Scatter analysis saved to {save_path}")

def plot_trajectory_comparison(target_pos, achieved_pos, save_path='trajectory_comparison.png'):
    """
    Plots the 3D trajectory of the target vs achieved end-effector positions.
    Args:
        target_pos: (N, 3) numpy array [x, y, z]
        achieved_pos: (N, 3) numpy array [x, y, z]
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Extract components
    tx, ty, tz = target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]
    ax_vals, ay, az = achieved_pos[:, 0], achieved_pos[:, 1], achieved_pos[:, 2]

    # Plot Trajectories
    # Target: Dashed Blue
    ax.plot(tx, ty, tz, label='Target Trajectory', color='royalblue', linestyle='--', linewidth=2, alpha=0.8)

    # Achieved: Solid Red
    ax.plot(ax_vals, ay, az, label='Achieved Trajectory', color='crimson', linewidth=2, alpha=0.9)

    # Markers for Start and End
    ax.scatter(tx[0], ty[0], tz[0], color='green', marker='o', s=100, label='Start Point', edgecolors='black')
    ax.scatter(tx[-1], ty[-1], tz[-1], color='black', marker='X', s=100, label='End Point')

    # Labels and Title
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.set_zlabel('Z Position (m)', fontsize=12)
    ax.set_title('Trajectory Comparison: Target vs Achieved', fontsize=14, pad=20)

    # Legend
    ax.legend(loc='best')

    # Helper to fix aspect ratio (Matplotlib 3D scales axes independently by default)
    set_axes_equal(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Trajectory comparison plot saved to {save_path}")

def set_axes_equal(ax):
    """
    Make axes of 3D plot have equal scale so that spheres appear as spheres,
    cubes as cubes, etc.
    """
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    # The plot bounding box is a sphere in the sense of the infinity
    # norm, hence I call half the max range the plot radius.
    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])
