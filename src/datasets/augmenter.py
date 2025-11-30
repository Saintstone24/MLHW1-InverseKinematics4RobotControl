#!/usr/bin/env python3
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import sys
import os
import re
import math
import argparse

# --- Model Definition (Must match the architecture in best_fk_model.pth) ---
class FKModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers, hidden_dim, activation_name):
        super(FKModel, self).__init__()
        layers = []
        if activation_name == 'relu':
            act_fn = nn.ReLU
        elif activation_name == 'tanh':
            act_fn = nn.Tanh
        else:
            act_fn = nn.Tanh

        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(act_fn())
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_fn())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# --- Utilities ---

def parse_columns_strict(df):
    """Identify column names to ensure correct CSV ordering."""
    cols = df.columns.tolist()
    q_pattern = re.compile(r'^q\d+$')
    dq_pattern = re.compile(r'^dq\d+$')

    q_cols = sorted([c for c in cols if q_pattern.match(c)])
    dq_cols = sorted([c for c in cols if dq_pattern.match(c)])

    has_z = 'z' in cols
    if has_z:
        pos_cols = ['x', 'y', 'z']
        vel_cols = ['dx', 'dy', 'dz']
    else:
        pos_cols = ['x', 'y']
        vel_cols = ['dx', 'dy']

    return q_cols, pos_cols, dq_cols, vel_cols

def generate_valid_q(num_samples, num_joints):
    """
    Generates q respecting joint limits:
    Joint 1: [-pi, pi], Others: [-1.8, 1.8]
    """
    q_new = np.zeros((num_samples, num_joints))
    q_new[:, 0] = np.random.uniform(-np.pi, np.pi, num_samples)
    if num_joints > 1:
        q_new[:, 1:] = np.random.uniform(-1.8, 1.8, (num_samples, num_joints - 1))
    return q_new

def generate_valid_dq(num_samples, num_joints):
    """
    Generates dq respecting perturbation limits (10 deg).
    """
    limit_rad = 10.0 * (np.pi / 180.0)
    valid_dq = []
    count = 0
    while count < num_samples:
        batch_size = (num_samples - count) * 2
        batch = np.random.uniform(-limit_rad, limit_rad, (batch_size, num_joints))

        # Ensure sum of abs movements is significant enough (avoids tiny jitters)
        abs_sum = np.sum(np.abs(batch), axis=1)
        mask = abs_sum > (limit_rad * 0.1) # Soft lower bound

        accepted = batch[mask]
        if len(accepted) > 0:
            valid_dq.append(accepted)
            count += len(accepted)

    valid_dq = np.vstack(valid_dq)[:num_samples]
    return valid_dq

def main():
    print("--- Robot Kinematics Dataset Enhancer (Physics Simulation Mode) ---")
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_path', type=str, help='Path to CSV dataset')
    parser.add_argument('model_path', type=str, help='Path to FK model (.pth)')
    args = parser.parse_args()

    if not os.path.exists(args.csv_path): sys.exit(f"Error: {args.csv_path} not found.")
    if not os.path.exists(args.model_path): sys.exit(f"Error: {args.model_path} not found.")

    print("\nGeneration Params:")
    print("Option 1: Enter percentage (e.g. '50')")
    print("Option 2: Enter counts (e.g. 'pos=50, pert=20')")
    param_str = input("Enter parameter: ").strip().lower()

    df = pd.read_csv(args.csv_path)
    total_original = len(df)
    n_pos = 0
    n_pert = 0

    if "pos=" in param_str and "pert=" in param_str:
        try:
            parts = param_str.split(',')
            for p in parts:
                if 'pos=' in p: n_pos = int(p.split('=')[1])
                if 'pert=' in p: n_pert = int(p.split('=')[1])
        except: sys.exit("Error parsing counts.")
    else:
        try:
            # Generate a number of positions an order of magnitude lower than the number of perturbations
            percentage = float(param_str)
            total_new = int(total_original * (percentage / 100.0))
            n_pos = int(math.sqrt(total_new / 10.0))
            if n_pos < 1: n_pos = 1
            n_pert = int(total_new / n_pos)
            print(f"Calculated: {n_pos} positions x {n_pert} perturbations")
        except: sys.exit("Invalid input.")

    # Parse columns to get order
    q_cols, pos_cols, dq_cols, vel_cols = parse_columns_strict(df)
    num_joints = len(q_cols)

    # 1. Load FK Model
    print(f"Loading FK model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, weights_only=False)
    config = checkpoint['config']
    scalers = checkpoint['scalers']

    # Handle scaler key variations
    x_mean = scalers.get('x_mean', scalers.get('X_mean'))
    x_scale = scalers.get('x_scale', scalers.get('X_scale'))
    y_mean = scalers.get('y_mean')
    y_scale = scalers.get('y_scale')

    model = FKModel(
        input_dim=config['input_dim'],
        output_dim=config['output_dim'],
        num_layers=config['num_layers'],
        hidden_dim=config['hidden_dim'],
        activation_name=config['activation_name']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    def run_fk(q_batch):
        """Runs FK model: q (scaled) -> x (scaled) -> x (real)"""
        # Scale Input
        q_norm = (q_batch - x_mean) / x_scale

        # Inference
        with torch.no_grad():
            x_norm = model(torch.tensor(q_norm, dtype=torch.float32)).numpy()

        # Unscale Output
        x_real = (x_norm * y_scale) + y_mean
        return x_real

    # 2. Generation Loop
    print(f"Generating samples...")

    # A. Generate Base Configurations (q)
    q_base_raw = generate_valid_q(n_pos, num_joints)

    # B. Compute Base Positions (x) using FK
    x_base_raw = run_fk(q_base_raw)

    # C. Expand for perturbations
    # Repeat each base config n_pert times
    q_expanded = np.repeat(q_base_raw, n_pert, axis=0)
    x_expanded = np.repeat(x_base_raw, n_pert, axis=0)

    # D. Generate Perturbations (dq)
    total_samples = n_pos * n_pert
    dq_raw = generate_valid_dq(total_samples, num_joints)

    # E. Compute Resulting Positions (x_next) using FK
    q_next = q_expanded + dq_raw
    x_next = run_fk(q_next)

    # F. Compute Differential (dx)
    # This is the "Physics" step: dx is the difference between two FK results
    dx_raw = x_next - x_expanded

    # 3. Save Data
    # Construct DataFrames with correct column names
    df_q = pd.DataFrame(q_expanded, columns=q_cols)
    df_x = pd.DataFrame(x_expanded, columns=pos_cols)
    df_dq = pd.DataFrame(dq_raw, columns=dq_cols)
    df_dx = pd.DataFrame(dx_raw, columns=vel_cols)

    # Concatenate columns
    df_synth = pd.concat([df_x, df_q, df_dx, df_dq], axis=1)

    # Ensure column order matches original DF
    df_synth = df_synth[df.columns]

    # Merge with original
    df_enhanced = pd.concat([df, df_synth], axis=0, ignore_index=True)

    base_name = os.path.splitext(args.csv_path)[0]
    eff_percent = int((len(df_synth) / total_original) * 100)
    new_filename = f"{base_name}_FK_perc{eff_percent}_enhanced.csv"

    df_enhanced.to_csv(new_filename, index=False)
    print(f"Saved enhanced dataset to: {new_filename}")
    print(f"Original: {len(df)} | New: {len(df_synth)} | Total: {len(df_enhanced)}")

if __name__ == "__main__":
    main()
