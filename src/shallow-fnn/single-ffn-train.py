#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Import Utils ---
utils_path = Path(__file__).resolve().parent.parent / 'utils'
sys.path.append(str(utils_path))

import data_utils
import plot_utils
try:
    from system_profiler import SystemProfiler
except ImportError:
    from contextlib import contextmanager
    @contextmanager
    def SystemProfiler(*args, **kwargs): yield None

# ==========================================
#        MANUAL CONFIGURATION SECTION
# ==========================================
MODEL_CONFIG = {
    'layers': 5,            # Number of hidden layers
    'units': 128,           # Neurons per hidden layer
    'activation': 'tanh',   # 'relu' or 'tanh'
    'dropout': 0.1,         # Dropout probability
    'epochs': 300,          # Training epochs
    'batch_size': 64,       # Batch size
    'learning_rate': 0.001, # Adam learning rate
    'scaler': StandardScaler, # CHANGED: StandardScaler is safer for Tanh/Physics loss
    'loss': 'physics',      # Options: 'mse', 'mae', 'huber', 'physics'
    'lambda_fk': 10.0       # Weight for physics loss term
}
# ==========================================

# --- FK MODEL DEFINITION ---
class FKModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers, hidden_dim, activation_name):
        super(FKModel, self).__init__()
        layers = []
        if activation_name == 'relu': act_fn = nn.ReLU
        elif activation_name == 'tanh': act_fn = nn.Tanh
        else: raise ValueError(f"Unknown activation: {activation_name}")

        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(act_fn())
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_fn())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class ScaledFKWrapper(nn.Module):
    """
    Wraps the raw FK model to handle normalization internally.
    """
    def __init__(self, raw_model, scalers, device):
        super(ScaledFKWrapper, self).__init__()
        self.raw_model = raw_model
        self.device = device

        # Robustly handle key naming differences
        x_mean = scalers.get('x_mean', scalers.get('X_mean'))
        x_scale = scalers.get('x_scale', scalers.get('X_scale'))
        y_mean = scalers.get('y_mean')
        y_scale = scalers.get('y_scale')

        self.q_mean = torch.tensor(x_mean, dtype=torch.float32).to(device)
        self.q_scale = torch.tensor(x_scale, dtype=torch.float32).to(device)
        self.pos_mean = torch.tensor(y_mean, dtype=torch.float32).to(device)
        self.pos_scale = torch.tensor(y_scale, dtype=torch.float32).to(device)

    def forward(self, q_raw):
        # 1. Normalize Input (q)
        q_norm = (q_raw - self.q_mean) / self.q_scale
        # 2. Inference
        pos_norm = self.raw_model(q_norm)
        # 3. Denormalize Output (x)
        pos_real = (pos_norm * self.pos_scale) + self.pos_mean
        return pos_real

# --- MAIN IK MODEL ---
class FFN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, units, activation, dropout):
        super(FFN, self).__init__()
        layers = []
        if activation == 'relu': act_fn = nn.ReLU
        else: act_fn = nn.Tanh()

        layers.append(nn.Linear(input_dim, units))
        layers.append(act_fn)
        if dropout > 0: layers.append(nn.Dropout(dropout))

        for _ in range(hidden_layers):
            layers.append(nn.Linear(units, units))
            layers.append(act_fn)
            if dropout > 0: layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(units, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_fk_model(path, device):
    if not os.path.exists(path):
        print(f"Error: FK model path {path} does not exist.")
        sys.exit(1)
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Reconstruct Raw Model
    raw_model = FKModel(**checkpoint['config']).to(device)
    raw_model.load_state_dict(checkpoint['model_state_dict'])
    raw_model.eval()

    # Wrap it
    wrapper = ScaledFKWrapper(raw_model, checkpoint['scalers'], device)
    return wrapper

def extract_scaler_params(scaler, device):
    """
    Extracts shift/scale for manual unscaling: x_real = (x_scaled * scale) + shift
    Correctly handles StandardScaler, RobustScaler, and MinMaxScaler.
    """
    if hasattr(scaler, 'mean_'):
        # StandardScaler: x_std = (x - mean) / scale  ->  x = x_std * scale + mean
        shift = torch.tensor(scaler.mean_, dtype=torch.float32).to(device)
        scale = torch.tensor(scaler.scale_, dtype=torch.float32).to(device)

    elif hasattr(scaler, 'center_'):
        # RobustScaler: x_rob = (x - center) / scale  ->  x = x_rob * scale + center
        shift = torch.tensor(scaler.center_, dtype=torch.float32).to(device)
        scale = torch.tensor(scaler.scale_, dtype=torch.float32).to(device)

    elif hasattr(scaler, 'min_'):
        # MinMaxScaler: x_s = (x - min) / (max - min)
        # sklearn stores min_ = -min/(max-min) and scale_ = 1/(max-min)
        # x_s = x * scale_ + min_
        # x = (x_s - min_) / scale_ = x_s * (1/scale_) + (-min_/scale_)

        scale_val = 1.0 / scaler.scale_
        shift_val = -scaler.min_ / scaler.scale_

        scale = torch.tensor(scale_val, dtype=torch.float32).to(device)
        shift = torch.tensor(shift_val, dtype=torch.float32).to(device)

    else:
        # Fallback (Identity)
        shift = torch.tensor(0.0).to(device)
        scale = torch.tensor(1.0).to(device)

    return shift, scale

# --- LOSS FUNCTIONS ---
class PhysicsInformedLoss(nn.Module):
    def __init__(self, fk_wrapper, device, lambda_fk=1.0):
        super().__init__()
        self.fk_wrapper = fk_wrapper
        self.device = device
        self.lambda_fk = lambda_fk
        self.mse = nn.MSELoss()

    def forward(self, dq_pred_scaled, dq_target_scaled, x_scaler_raw, y_scaler_raw, raw_batch):
        # 1. Data Loss
        loss_q = self.mse(dq_pred_scaled, dq_target_scaled)

        # 2. Physics Loss (Positional Check)
        # Unscale dq prediction to REAL units
        shift_y, scale_y = extract_scaler_params(y_scaler_raw, self.device)
        dq_pred_real = (dq_pred_scaled * scale_y) + shift_y

        # Extract [x, q, dx] from raw batch
        total_cols = raw_batch.shape[1]

        # Heuristic to find split points.
        # For 'Standard' mode inputs are: [x, y, (z)], [q1...qn], [dx, dy, (dz)]
        if total_cols == 7: n_x, n_q = 2, 3   # 2D
        elif total_cols == 10: n_x, n_q = 3, 4 # 3D (4J)
        elif total_cols == 12: n_x, n_q = 3, 6 # 3D (6J)
        else: return loss_q # Skip physics if dims ambiguous

        x_curr = raw_batch[:, :n_x]
        q_curr = raw_batch[:, n_x:n_x+n_q]
        dx_target = raw_batch[:, n_x+n_q:]

        # Physics: FK(q + dq) should approx (x + dx)
        q_next_pred = q_curr + dq_pred_real
        x_next_pred = self.fk_wrapper(q_next_pred) # Returns real position

        x_next_target = x_curr + dx_target

        loss_phy = self.mse(x_next_pred, x_next_target)

        return loss_q + (self.lambda_fk * loss_phy)

def compute_cartesian_metrics(dq_pred, df, q_cols, pos_cols, vel_cols, fk_wrapper, device):
    """
    Computes Cartesian metrics using Positional FK: f(q+dq) - x ~ dx
    """
    q_curr = df[q_cols].values.astype(np.float32)
    x_curr = df[pos_cols].values.astype(np.float32)
    dx_target = df[vel_cols].values.astype(np.float32)
    dq_pred = dq_pred.astype(np.float32)

    # Convert to tensors
    q_curr_t = torch.tensor(q_curr, dtype=torch.float32).to(device)
    dq_pred_t = torch.tensor(dq_pred, dtype=torch.float32).to(device)

    # Run FK
    with torch.no_grad():
        q_next = q_curr_t + dq_pred_t
        x_next = fk_wrapper(q_next).cpu().numpy()

    # Derived DX
    dx_pred = x_next - x_curr

    mse = mean_squared_error(dx_target, dx_pred)
    mae = mean_absolute_error(dx_target, dx_pred)

    return mse, mae, dx_pred, dx_target

def train_epoch_model(model, X_train, y_train, X_val, y_val, config, device, fk_wrapper=None, raw_train_X=None, scalers=None):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.MSELoss()

    phy_loss_fn = None
    if config['loss'] == 'physics' and fk_wrapper:
        phy_loss_fn = PhysicsInformedLoss(fk_wrapper, device, lambda_fk=config['lambda_fk'])

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
        torch.tensor(raw_train_X, dtype=torch.float32)
    )
    loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(config['epochs']):
        model.train()
        epoch_loss = 0
        for bx, by, b_raw in loader:
            bx, by, b_raw = bx.to(device), by.to(device), b_raw.to(device)
            optimizer.zero_grad()
            pred = model(bx)

            if phy_loss_fn:
                loss = phy_loss_fn(pred, by, scalers[0], scalers[1], b_raw)
            else:
                loss = criterion(pred, by)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        history['train_loss'].append(epoch_loss / len(loader))

        model.eval()
        with torch.no_grad():
            v_pred = model(torch.tensor(X_val, dtype=torch.float32).to(device))
            v_loss = criterion(v_pred, torch.tensor(y_val, dtype=torch.float32).to(device))
            history['val_loss'].append(v_loss.item())

    return model, history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv', type=str)
    parser.add_argument('test_csv', type=str)
    parser.add_argument('--fk_model', type=str, default=None, help='Path to FK model .pth')
    args = parser.parse_args()

    print(f"Loading Raw Data...")
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, dim_str = data_utils.parse_columns(df_train)

    print("\n--- Feature Engineering ---")
    print("1. Standard (x, q, dx)")
    print("2. Reduction (q, dx)")
    print("3. Augmentation (x, q, sin, cos, dx)")
    choice = input("Select (1-3): ").strip()
    mode_map = {'1': 'standard', '2': 'reduction', '3': 'augmentation'}
    mode = mode_map.get(choice, 'standard')

    # Force standard if physics loss
    if MODEL_CONFIG['loss'] == 'physics' and mode == 'reduction':
        print("Physics loss requires Position. Switching to Standard.")
        mode = 'standard'

    X_train_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    y_train_full = df_train[dq_cols].values.astype(np.float32)
    X_test_curr, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test_full = df_test[dq_cols].values.astype(np.float32)

    device = get_device()

    # Load FK for Metrics (and loss if selected)
    fk_wrapper = None
    if args.fk_model:
        print(f"Loading FK Model: {args.fk_model}")
        fk_wrapper = load_fk_model(args.fk_model, device)
    elif MODEL_CONFIG['loss'] == 'physics':
        sys.exit("Error: loss='physics' requires --fk_model")

    # --- Phase 2: Final Training ---
    print("\n--- Training FFN ---")
    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_handcrafted")

    with SystemProfiler(plot_output=f"{file_prefix}_profile.png", csv_tag="ffn_train", print_report=True):
        scaler_X = MODEL_CONFIG['scaler']()
        scaler_y = MODEL_CONFIG['scaler']()

        X_tr_s = scaler_X.fit_transform(X_train_curr)
        y_tr_s = scaler_y.fit_transform(y_train_full)
        X_ts_s = scaler_X.transform(X_test_curr)

        model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], MODEL_CONFIG['layers'], MODEL_CONFIG['units'], MODEL_CONFIG['activation'], MODEL_CONFIG['dropout'])

        model, _ = train_epoch_model(
            model, X_tr_s, y_tr_s, X_ts_s, scaler_y.transform(y_test_full),
            MODEL_CONFIG, device, fk_wrapper,
            raw_train_X=X_train_curr, scalers=(scaler_X, scaler_y)
        )

        # Evaluate
        model.eval()
        with torch.no_grad():
            preds_s = model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
            preds = scaler_y.inverse_transform(preds_s)

        r2 = r2_score(y_test_full, preds)
        mse = mean_squared_error(y_test_full, preds)
        print(f"Joint R2: {r2:.4f} | Joint MSE: {mse:.6f}")

        # Cartesian Metrics
        cart_mse = 0.0
        if fk_wrapper:
            cart_mse, cart_mae, dx_pred, dx_target = compute_cartesian_metrics(
                preds, df_test, q_cols, pos_cols, vel_cols, fk_wrapper, device
            )
            print(f"Cartesian MSE: {cart_mse:.6f} | Cartesian MAE: {cart_mae:.6f}")

            plot_utils.plot_scatter_analysis(preds, y_test_full, dx_pred, dx_target, f"{file_prefix}_cartesian_scatter.png")
            plot_utils.plot_error_distribution(dx_target, dx_pred, f"{file_prefix}_cartesian_error_dist.png")
        else:
            print("Skipping Cartesian metrics (No FK model provided).")
            plot_utils.plot_error_distribution(y_test_full, preds, f"{file_prefix}_joint_error_dist.png")

if __name__ == "__main__":
    main()
