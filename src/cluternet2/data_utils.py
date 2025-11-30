import pandas as pd
import numpy as np
import torch
import itertools

def get_joint_columns(df):
    """Detects joint columns (q1, q2...) and derivative columns (dq1...)."""
    cols = df.columns
    # Sort to ensure q1, q2, q3 order
    q_cols = sorted([c for c in cols if c.startswith('q') and not c.startswith('dq')])
    dq_cols = sorted([c for c in cols if c.startswith('dq')])
    return q_cols, dq_cols

def get_cartesian_columns(df):
    """Detects cartesian columns. Checks for z/dz to determine dimensionality."""
    cols = df.columns
    has_z = 'z' in cols and 'dz' in cols

    if has_z:
        x_cols = ['x', 'y', 'z']
        dx_cols = ['dx', 'dy', 'dz']
    else:
        x_cols = ['x', 'y']
        dx_cols = ['dx', 'dy']
    return x_cols, dx_cols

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
    df['partition_key'] = df[q_cols].apply(lambda row: get_partition_key(row.values), axis=1)

    unique_keys = df['partition_key'].unique()
    for key in unique_keys:
        partitions[key] = df[df['partition_key'] == key].copy()

    df.drop(columns=['partition_key'], inplace=True)
    return partitions

def fill_partitions(partitions, min_samples, fk_model, n_joints, is_3d, device='cpu'):
    """
    Ensures every partition has at least min_samples using synthetic data generation.
    fk_model: Should be a callable that takes a tensor of 'q' and returns 'x'.
              (Ideally a wrapped model that handles scaling internally).
    """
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
