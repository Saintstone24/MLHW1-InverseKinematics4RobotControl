#!/usr/bin/env python3
import pandas as pd
import numpy as np
import os
import re
import sys
import torch
import itertools

# ==========================================
# 1. Parsing & Transformation (From User)
# ==========================================

def parse_columns(df):
    """
    Identifies column groups for q, dq, x, dx.
    Assumes standard naming: q1..qn, dq1..dqn, x, y, z, dx, dy, dz.
    """
    cols = df.columns.tolist()

    q_pattern = re.compile(r'^q\d+$')
    dq_pattern = re.compile(r'^dq\d+$')

    q_cols = sorted([c for c in cols if q_pattern.match(c)])
    dq_cols = sorted([c for c in cols if dq_pattern.match(c)])

    if 'z' in cols:
        pos_cols = ['x', 'y', 'z']
        vel_cols = ['dx', 'dy', 'dz']
        dim_str = "3D"
    else:
        pos_cols = ['x', 'y']
        vel_cols = ['dx', 'dy']
        dim_str = "2D"

    return q_cols, dq_cols, pos_cols, vel_cols, dim_str

def transform_features(df, q_cols, pos_cols, vel_cols, mode):
    """
    Applies Feature Reduction or Augmentation based on user mode.
    """
    # Start with q and dx (always needed in some form)
    features_df = df[q_cols + vel_cols].copy()

    # Handle Position Columns (x, y, z)
    if mode == 'reduction':
        pass
    else:
        features_df = pd.concat([df[pos_cols], features_df], axis=1)

    # Handle Augmentation (sin/cos)
    if mode == 'augmentation':
        for q in q_cols:
            features_df[f'sin_{q}'] = np.sin(df[q])
            features_df[f'cos_{q}'] = np.cos(df[q])

    # Convert to float32 for ML
    X = features_df.values.astype(np.float32)
    feature_names = features_df.columns.tolist()

    return X, feature_names

def load_and_process_data(filepath, mode, is_train=True, q_cols_ref=None, pos_cols_ref=None, vel_cols_ref=None):
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)

    df = pd.read_csv(filepath)

    q_cols, dq_cols, pos_cols, vel_cols, dim_str = parse_columns(df)

    if not is_train:
        if q_cols != q_cols_ref or pos_cols != pos_cols_ref or vel_cols != vel_cols_ref:
            print("Error: Train and Test column mismatch.")
            sys.exit(1)

    X, feature_names = transform_features(df, q_cols, pos_cols, vel_cols, mode)
    y = df[dq_cols].values.astype(np.float32)

    return X, y, dim_str, feature_names, (q_cols, dq_cols, pos_cols, vel_cols)

def get_filename_prefix(csv_path, mode):
    base = os.path.splitext(os.path.basename(csv_path))[0]
    clean_name = re.sub(r'_?train_?', '', base, flags=re.IGNORECASE)
    clean_name = clean_name.strip('_')
    if not clean_name:
        clean_name = "dataset"
    return f"{clean_name}_{mode}"

# ==========================================
# 2. Compatibility Wrappers (For IK Main)
# ==========================================

def get_joint_columns(df):
    """Wrapper to maintain interface with IK main.py"""
    q, dq, _, _, _ = parse_columns(df)
    return q, dq

def get_cartesian_columns(df):
    """Wrapper to maintain interface with IK main.py"""
    _, _, pos, vel, _ = parse_columns(df)
    return pos, vel

# ==========================================
# 3. Partitioning & Augmentation (For IK MoE)
# ==========================================

def get_partition_key(q_values):
    """
    Returns a bitmask string based on the sign of joint angles.
    1 if q >= 0, 0 if q < 0.
    """
    mask = (q_values >= 0).astype(int)
    return "".join(map(str, mask))

def partition_dataset(df, q_cols):
    """Splits the dataframe into a dictionary {bitmask: sub_dataframe}."""
    partitions = {}
    # We create a temporary column for grouping
    # Use apply on the subset of q_columns
    df['partition_key'] = df[q_cols].apply(lambda row: get_partition_key(row.values), axis=1)

    unique_keys = df['partition_key'].unique()
    for key in unique_keys:
        partitions[key] = df[df['partition_key'] == key].copy()

    df.drop(columns=['partition_key'], inplace=True)
    return partitions

def fill_partitions(partitions, min_samples, fk_model, n_joints, is_3d, device='cpu'):
    """
    Ensures every partition has at least min_samples using synthetic data generation.
    fk_model: Should be a callable (e.g., ScaledFKWrapper) that takes tensor 'q' and returns 'x'.
    """
    # Generate all possible binary masks for n_joints
    all_masks = ["".join(seq) for seq in itertools.product("01", repeat=n_joints)]

    for mask in all_masks:
        if mask not in partitions:
            partitions[mask] = pd.DataFrame()

        current_len = len(partitions[mask])
        needed = min_samples - current_len

        if needed > 0:
            print(f"Partition {mask}: Filling {needed} samples...")
            new_rows = []

            # Limits: Joint 1 [-pi, pi], Others [-1.8, 1.8]
            added = 0
            while added < needed:
                # 1. Sample Q based on mask constraints
                q_sample = []
                for j_idx, bit in enumerate(mask):
                    limit_l = -1.8
                    limit_h = 1.8
                    if j_idx == 0:
                        limit_l, limit_h = -np.pi, np.pi

                    if bit == '1':
                        val = np.random.uniform(0, limit_h)
                    else:
                        val = np.random.uniform(limit_l, 0)
                    q_sample.append(val)

                q_arr = np.array(q_sample)
                q_tensor = torch.tensor(q_arr, dtype=torch.float32).unsqueeze(0).to(device)

                # 2. Compute X using FK (Model handles scaling)
                with torch.no_grad():
                    x = fk_model(q_tensor).cpu().numpy().flatten()

                # 3. Sample valid dq
                valid_dq = False
                dq = None
                while not valid_dq:
                    dq = np.random.uniform(-0.1745, 0.1745, size=n_joints)
                    if np.sum(np.abs(dq)) > 0.1745:
                        valid_dq = True

                # 4. Compute X_next
                q_next = q_arr + dq
                q_next_tensor = torch.tensor(q_next, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    x_next = fk_model(q_next_tensor).cpu().numpy().flatten()

                dx = x_next - x

                # 5. Pack row
                row = {}
                col_names_x = ['x', 'y', 'z'] if is_3d else ['x', 'y']
                col_names_dx = ['dx', 'dy', 'dz'] if is_3d else ['dx', 'dy']

                for i, name in enumerate(col_names_x): row[name] = x[i]
                for i, name in enumerate(col_names_dx): row[name] = dx[i]
                for i in range(n_joints):
                    row[f'q{i+1}'] = q_arr[i]
                    row[f'dq{i+1}'] = dq[i]

                new_rows.append(row)
                added += 1

            if new_rows:
                df_synth = pd.DataFrame(new_rows)
                partitions[mask] = pd.concat([partitions[mask], df_synth], ignore_index=True)

    return partitions
