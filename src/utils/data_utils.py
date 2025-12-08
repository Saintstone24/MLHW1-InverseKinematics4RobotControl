#!/usr/bin/env python3
import pandas as pd
import numpy as np
import os
import re
import sys
import torch
import torch.nn as nn
import itertools
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. System & Torch Utils
# ==========================================

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_loader(X, y, batch_size=32, shuffle=False):
    """Creates a PyTorch DataLoader from numpy arrays."""
    tensor_x = torch.tensor(X, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=batch_size, shuffle=shuffle)

class EarlyStopping:
    """
    Implements early stopping. Defaults to 10^-4 as minimum delta and 5 epochs for patience
    """
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def save_results_csv(results_list, filename):
    """
    Writes the pandas dataframe into a csv
    """
    df = pd.DataFrame(results_list)
    df.to_csv(filename, index=False)
    print(f"Results saved to: {filename}")
    return df

# ==========================================
# 2. Physics & Metrics
# ==========================================

class PhysicsInformedLoss(nn.Module):
    """
    Encodes the physics based loss into a nn.Module subclass. This gets called as a criterion in the ffn grid search
    """
    def __init__(self, fk_wrapper, scaler_X, scaler_y, lambda_pinn=0.1, base_loss='mse', dim_info=None, device='cpu'):
        super().__init__()
        self.fk = fk_wrapper
        self.lambda_pinn = lambda_pinn
        self.device = device
        self.base_criterion = nn.L1Loss() if base_loss == 'mae' else nn.MSELoss()
        self.dim_info = dim_info

        if hasattr(scaler_X, 'mean_'):
            self.register_buffer('X_mean', torch.tensor(scaler_X.mean_, dtype=torch.float32))
            self.register_buffer('X_scale', torch.tensor(scaler_X.scale_, dtype=torch.float32))
        else:
            self.register_buffer('X_mean', torch.zeros(scaler_X.n_features_in_))
            self.register_buffer('X_scale', torch.ones(scaler_X.n_features_in_))

        if hasattr(scaler_y, 'mean_'):
            self.register_buffer('y_mean', torch.tensor(scaler_y.mean_, dtype=torch.float32))
            self.register_buffer('y_scale', torch.tensor(scaler_y.scale_, dtype=torch.float32))
        else:
            self.register_buffer('y_mean', torch.zeros(scaler_y.n_features_in_))
            self.register_buffer('y_scale', torch.ones(scaler_y.n_features_in_))

        self.to(device)

    def forward(self, pred_scaled, target_scaled, inputs_scaled):
        loss_data = self.base_criterion(pred_scaled, target_scaled)
        if self.lambda_pinn == 0.0: return loss_data

        dq_pred_real = pred_scaled * self.y_scale + self.y_mean
        X_real = inputs_scaled * self.X_scale + self.X_mean

        n_p = self.dim_info['n_pos']
        n_q = self.dim_info['n_q']

        x_curr = X_real[:, :n_p]
        q_curr = X_real[:, n_p : n_p+n_q]
        dx_input = X_real[:, n_p+n_q:]

        x_next_pred = self.fk(q_curr + dq_pred_real)
        x_next_target = x_curr + dx_input
        loss_physics = nn.MSELoss()(x_next_pred, x_next_target)

        return loss_data + (self.lambda_pinn * loss_physics)

def compute_cartesian_error(dq_pred, q_curr, x_curr, dx_target, fk_wrapper, device):
    if isinstance(dq_pred, torch.Tensor): dq_pred = dq_pred.cpu().numpy()
    if isinstance(q_curr, torch.Tensor): q_curr = q_curr.cpu().numpy()

    fk_wrapper.to(device)
    fk_wrapper.eval()

    q_curr_t = torch.tensor(q_curr, dtype=torch.float32).to(device)
    dq_pred_t = torch.tensor(dq_pred, dtype=torch.float32).to(device)

    with torch.no_grad():
        q_next = q_curr_t + dq_pred_t
        x_next_pred = fk_wrapper(q_next).cpu().numpy()

    dx_achieved = x_next_pred - x_curr
    mse = mean_squared_error(dx_target, dx_achieved)
    return mse, dx_achieved

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)

        if isinstance(criterion, PhysicsInformedLoss):
            loss = criterion(outputs, targets, inputs)
        else:
            loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(loader.dataset)

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            if isinstance(criterion, PhysicsInformedLoss):
                loss = criterion(outputs, targets, inputs)
            else:
                loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    total_loss = running_loss / len(loader.dataset)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    r2 = r2_score(all_targets, all_preds)
    return total_loss, r2

# ==========================================
# 3. Data Parsing
# ==========================================

def parse_columns(df):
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

def get_robot_config_str(df):
    """
    Detects robot config string like '2D_3J' or '3D_6J'.
    """
    q_cols, _, _, _, dim_str = parse_columns(df)
    n_joints = len(q_cols)
    return f"{dim_str}_{n_joints}J"

def transform_features(df, q_cols, pos_cols, vel_cols, mode):
    features_df = df[q_cols + vel_cols].copy()
    if mode == 'reduction':
        pass
    else:
        features_df = pd.concat([df[pos_cols], features_df], axis=1)

    if mode == 'augmentation':
        for q in q_cols:
            features_df[f'sin_{q}'] = np.sin(df[q])
            features_df[f'cos_{q}'] = np.cos(df[q])

    X = features_df.values.astype(np.float32)
    feature_names = features_df.columns.tolist()
    return X, feature_names

def get_filename_prefix(csv_path, mode, df=None):
    """
    Generates a standardized filename prefix.
    If df is provided, it appends the robot config (e.g. _3D_6J).
    """
    base = os.path.splitext(os.path.basename(csv_path))[0]

    # Remove common suffixes to keep it clean
    clean_name = re.sub(r'(_?train_?|_?test_?)', '', base, flags=re.IGNORECASE)
    clean_name = clean_name.strip('_')
    if not clean_name: clean_name = "dataset"

    prefix = f"{clean_name}_{mode}"

    if df is not None:
        config_str = get_robot_config_str(df)
        prefix += f"_{config_str}"

    return prefix

# ==========================================
# 4. Partitioning & Atomization (MoE)
# ==========================================

def get_sign_key(q_values):
    """Level 1: Bitmask based on sign (1 if >=0). 2^n partitions."""
    mask = (q_values >= 0).astype(int)
    return "".join(map(str, mask))

def get_quadrant_key(q_values):
    """
    Level 2: Splits joint range into 4 bins. 4^n partitions.
    Bins: 0:[-inf, -0.9), 1:[-0.9, 0), 2:[0, 0.9), 3:[0.9, inf]
    """
    out = []
    for val in q_values:
        if val < -0.9: out.append("0")
        elif val < 0: out.append("1")
        elif val < 0.9: out.append("2")
        else: out.append("3")
    return "".join(out)

def partition_dataset(df, q_cols, mode='sign'):
    """Splits dataframe into {mask: sub_df} based on partition mode."""
    partitions = {}

    if mode == 'sign':
        keys = df[q_cols].apply(lambda row: get_sign_key(row.values), axis=1)
    elif mode == 'quadrant':
        keys = df[q_cols].apply(lambda row: get_quadrant_key(row.values), axis=1)
    else:
        raise ValueError(f"Unknown partition mode: {mode}")

    unique_keys = keys.unique()
    for key in unique_keys:
        partitions[key] = df[keys == key].copy()

    return partitions

def _sample_q_for_partition(mask, n_joints, mode):
    """Helper: Samples a random configuration q that satisfies the partition mask."""
    q_sample = []

    for j_idx, bit in enumerate(mask):
        limit_l, limit_h = -1.8, 1.8
        if j_idx == 0: limit_l, limit_h = -np.pi, np.pi

        if mode == 'sign':
            # 0: Negative, 1: Positive
            if bit == '1': low, high = 0, limit_h
            else:          low, high = limit_l, 0

        elif mode == 'quadrant':
            # 0: [min, -0.9), 1: [-0.9, 0), 2: [0, 0.9), 3: [0.9, max]
            thresh_neg, thresh_pos = -0.9, 0.9

            if bit == '0': low, high = limit_l, thresh_neg
            elif bit == '1': low, high = thresh_neg, 0
            elif bit == '2': low, high = 0, thresh_pos
            elif bit == '3': low, high = thresh_pos, limit_h

        val = np.random.uniform(low, high)
        q_sample.append(val)

    return np.array(q_sample)

def fill_partitions(partitions, min_samples, fk_model, n_joints, is_3d, device='cpu', mode='sign'):
    """
    Augments partitions with synthetic data to reach min_samples.
    Supports 'sign' (2 states) and 'quadrant' (4 states) modes.
    """
    fk_model.to(device)
    fk_model.eval()

    # Determine alphabet for mask generation
    if mode == 'sign': alphabet = "01"
    elif mode == 'quadrant': alphabet = "0123"
    else: raise ValueError(f"Unknown mode: {mode}")

    all_masks = ["".join(seq) for seq in itertools.product(alphabet, repeat=n_joints)]

    for mask in all_masks:
        if mask not in partitions:
            partitions[mask] = pd.DataFrame()

        current_len = len(partitions[mask])
        needed = min_samples - current_len

        if needed > 0:
            # print(f"Partition {mask}: Generating {needed} synthetic samples...")
            new_rows = []
            added = 0

            while added < needed:
                # 1. Sample Q (Delegated to helper)
                q_arr = _sample_q_for_partition(mask, n_joints, mode)
                q_tensor = torch.tensor(q_arr, dtype=torch.float32).unsqueeze(0).to(device)

                # 2. FK(q) -> x
                with torch.no_grad():
                    x = fk_model(q_tensor).cpu().numpy().flatten()

                # 3. Sample dq (Constraint: |dq| > 10deg total, |dqi| < 10deg)
                valid_dq = False
                dq = None
                while not valid_dq:
                    dq = np.random.uniform(-0.1745, 0.1745, size=n_joints)
                    if np.sum(np.abs(dq)) > 0.1745:
                        valid_dq = True

                # 4. FK(q+dq) -> x_next
                q_next = q_arr + dq
                q_next_t = torch.tensor(q_next, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    x_next = fk_model(q_next_t).cpu().numpy().flatten()

                dx = x_next - x

                # 5. Pack Data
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
