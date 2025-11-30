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
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')

# --- Import Utils ---
utils_path = Path(__file__).resolve().parent.parent / 'utils'
sys.path.append(str(utils_path))

import data_utils
import plot_utils

# ==========================================
#        MANUAL CONFIGURATION SECTION
# ==========================================
MODEL_CONFIG = {
    'layers': 5,
    'units': 128,
    'activation': 'tanh',
    'dropout': 0.1,
    'epochs': 20,
    'batch_size': 64,
    'learning_rate': 0.001,
    'scaler': StandardScaler,
    'loss': 'physics',      # Options: 'mse', 'mae', 'physics'
    'lambda_fk': 10.0,
    'k_folds': 5            # New: Number of CV folds for stability check
}
# ==========================================

# --- MODEL DEFINITIONS (Copied from your script) ---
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
    def __init__(self, raw_model, scalers, device):
        super(ScaledFKWrapper, self).__init__()
        self.raw_model = raw_model
        self.device = device
        x_mean = scalers.get('x_mean', scalers.get('X_mean'))
        x_scale = scalers.get('x_scale', scalers.get('X_scale'))
        y_mean = scalers.get('y_mean')
        y_scale = scalers.get('y_scale')
        self.q_mean = torch.tensor(x_mean, dtype=torch.float32).to(device)
        self.q_scale = torch.tensor(x_scale, dtype=torch.float32).to(device)
        self.pos_mean = torch.tensor(y_mean, dtype=torch.float32).to(device)
        self.pos_scale = torch.tensor(y_scale, dtype=torch.float32).to(device)

    def forward(self, q_raw):
        q_norm = (q_raw - self.q_mean) / self.q_scale
        pos_norm = self.raw_model(q_norm)
        pos_real = (pos_norm * self.pos_scale) + self.pos_mean
        return pos_real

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

# --- UTILS ---
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_fk_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    raw_model = FKModel(**checkpoint['config']).to(device)
    raw_model.load_state_dict(checkpoint['model_state_dict'])
    raw_model.eval()
    return ScaledFKWrapper(raw_model, checkpoint['scalers'], device)

class PhysicsInformedLoss(nn.Module):
    def __init__(self, fk_wrapper, device, lambda_fk=1.0):
        super().__init__()
        self.fk_wrapper = fk_wrapper
        self.device = device
        self.lambda_fk = lambda_fk
        self.mse = nn.MSELoss()

    def forward(self, dq_pred_scaled, dq_target_scaled, x_scaler, y_scaler, raw_batch):
        # Data Loss
        loss_q = self.mse(dq_pred_scaled, dq_target_scaled)

        # Physics Loss
        # We need raw dimensions to split raw_batch correctly
        total_cols = raw_batch.shape[1]
        if total_cols == 7: n_x, n_q = 2, 3
        elif total_cols == 10: n_x, n_q = 3, 4
        elif total_cols == 12: n_x, n_q = 3, 6
        else: return loss_q

        # Unscale Prediction
        shift_y = torch.tensor(y_scaler.mean_, dtype=torch.float32).to(self.device)
        scale_y = torch.tensor(y_scaler.scale_, dtype=torch.float32).to(self.device)
        dq_pred_real = (dq_pred_scaled * scale_y) + shift_y

        x_curr = raw_batch[:, :n_x]
        q_curr = raw_batch[:, n_x:n_x+n_q]
        dx_target = raw_batch[:, n_x+n_q:]

        # FK Check
        q_next_pred = q_curr + dq_pred_real
        x_next_pred = self.fk_wrapper(q_next_pred)
        x_next_target = x_curr + dx_target

        loss_phy = self.mse(x_next_pred, x_next_target)
        return loss_q + (self.lambda_fk * loss_phy)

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
        torch.tensor(raw_train_X if raw_train_X is not None else np.zeros_like(X_train), dtype=torch.float32)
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

# --- PHASE 1: CROSS VALIDATION ---
def run_cross_validation(X, y, X_raw, config, device, fk_wrapper=None, file_prefix=""):
    print(f"\n--- Phase 1: {config['k_folds']}-Fold Cross Validation (Stability Check) ---")
    kf = KFold(n_splits=config['k_folds'], shuffle=True, random_state=42)

    fold_train_curves = []
    fold_val_curves = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"Running Fold {fold+1}/{config['k_folds']}...")

        # Split
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        X_raw_tr = X_raw[train_idx]

        # Scale (Fit on Train ONLY)
        scaler_X = config['scaler']()
        scaler_y = config['scaler']()
        X_tr_s = scaler_X.fit_transform(X_tr)
        y_tr_s = scaler_y.fit_transform(y_tr)
        X_val_s = scaler_X.transform(X_val)
        y_val_s = scaler_y.transform(y_val)

        # Model
        model = FFN(X_tr.shape[1], y_tr.shape[1], config['layers'], config['units'], config['activation'], config['dropout'])

        # Train
        _, history = train_epoch_model(
            model, X_tr_s, y_tr_s, X_val_s, y_val_s,
            config, device, fk_wrapper, X_raw_tr, (scaler_X, scaler_y)
        )

        fold_train_curves.append(history['train_loss'])
        fold_val_curves.append(history['val_loss'])

    # Aggregate
    train_arr = np.array(fold_train_curves) # (k, epochs)
    val_arr = np.array(fold_val_curves)     # (k, epochs)

    t_mean, t_std = np.mean(train_arr, axis=0), np.std(train_arr, axis=0)
    v_mean, v_std = np.mean(val_arr, axis=0), np.std(val_arr, axis=0)

    # Plot using the new util
    plot_utils.plot_learning_curve_with_std(
        t_mean, t_std, v_mean, v_std,
        filename=f"{file_prefix}_cv_stability.png"
    )

def compute_cartesian_metrics(dq_pred, q_curr, x_curr, dx_target, fk_wrapper, device):
    """
    Computes Cartesian error using the learned FK model.
    All inputs are expected to be in their REAL (unscaled) units.

    Args:
        dq_pred (np.array): The predicted joint displacement (output of your FFN).
        q_curr (np.array): Current joint configuration.
        x_curr (np.array): Current Cartesian position.
        dx_target (np.array): The Desired Cartesian displacement.
        fk_wrapper (nn.Module): The ScaledFKWrapper that handles normalization internally.
        device (torch.device): CPU or CUDA.

    Returns:
        mse_cartesian (float): The Mean Squared Error in Cartesian space.
        dx_achieved (np.array): The actual displacement achieved by the predicted dq.
    """
    # 1. Convert inputs to PyTorch Tensors
    dq_pred_t = torch.tensor(dq_pred, dtype=torch.float32).to(device)
    q_curr_t = torch.tensor(q_curr, dtype=torch.float32).to(device)

    # 2. Predict the next position using the Forward Kinematics Model
    with torch.no_grad():
        # q_next = q_current + dq_predicted
        q_next = q_curr_t + dq_pred_t

        # x_next = FK(q_next)
        # Note: fk_wrapper handles the normalization of q and un-normalization of x internally
        x_next_pred = fk_wrapper(q_next)

    # 3. Convert back to Numpy for metric calculation
    x_next_pred_np = x_next_pred.cpu().numpy()

    # 4. Calculate achieved displacement (Where did we actually end up?)
    dx_achieved = x_next_pred_np - x_curr

    # 5. Calculate Error (Difference between what we WANTED (dx_target) and what we GOT)
    # Using Mean Squared Error
    mse_cartesian = mean_squared_error(dx_target, dx_achieved)

    return mse_cartesian, dx_achieved

# --- MAIN ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv', type=str)
    parser.add_argument('test_csv', type=str)
    parser.add_argument('--fk_model', type=str, default=None)
    args = parser.parse_args()

    # Load Data
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    print("\n--- Feature Engineering ---")
    print("1. Standard (x, q, dx)")
    print("2. Reduction (q, dx)")
    print("3. Augmentation (x, q, sin, cos, dx)")
    choice = input("Select (1-3): ").strip()
    mode = {'1':'standard', '2':'reduction', '3':'augmentation'}.get(choice, 'standard')

    if MODEL_CONFIG['loss'] == 'physics' and mode == 'reduction':
        print("Physics loss requires Position. Switching to Standard.")
        mode = 'standard'

    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_single_ffn")

    X_train_curr, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    y_train_full = df_train[dq_cols].values.astype(np.float32)
    X_test_curr, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test_full = df_test[dq_cols].values.astype(np.float32)

    device = get_device()
    fk_wrapper = load_fk_model(args.fk_model, device) if args.fk_model else None

    # 1. RUN STABILITY ANALYSIS
    run_cross_validation(X_train_curr, y_train_full, X_train_curr, MODEL_CONFIG, device, fk_wrapper, file_prefix)

    # 2. RUN FINAL TRAINING (Full Dataset)
    print("\n--- Phase 2: Final Model Training (Full Dataset) ---")
    scaler_X = MODEL_CONFIG['scaler']()
    scaler_y = MODEL_CONFIG['scaler']()

    X_tr_s = scaler_X.fit_transform(X_train_curr)
    y_tr_s = scaler_y.fit_transform(y_train_full)
    X_ts_s = scaler_X.transform(X_test_curr)

    final_model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], MODEL_CONFIG['layers'], MODEL_CONFIG['units'], MODEL_CONFIG['activation'], MODEL_CONFIG['dropout'])

    # We pass X_ts_s as validation here just to watch it, but we use all X_tr_s for training
    final_model, _ = train_epoch_model(
        final_model, X_tr_s, y_tr_s, X_ts_s, scaler_y.transform(y_test_full),
        MODEL_CONFIG, device, fk_wrapper, X_train_curr, (scaler_X, scaler_y)
    )

    # 3. FINAL EVALUATION
    final_model.eval()
    with torch.no_grad():
        preds_s = final_model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
        preds = scaler_y.inverse_transform(preds_s)

# ... (after Phase 2 training and unscaling predictions) ...

    r2 = r2_score(y_test_full, preds)
    mse = mean_squared_error(y_test_full, preds)
    print(f"\nFinal Test Results (Joint Space) -> R2: {r2:.4f} | MSE: {mse:.6e}")

    # --- CARTESIAN CHECK ---
    if fk_wrapper:
        print("\n--- Performing Cartesian Verification ---")

        # Extract the necessary raw columns for verification
        q_curr = df_test[q_cols].values.astype(np.float32)
        x_curr = df_test[pos_cols].values.astype(np.float32)
        dx_target = df_test[vel_cols].values.astype(np.float32)

        # Call the local function
        cart_mse, dx_achieved = compute_cartesian_metrics(
            preds, q_curr, x_curr, dx_target, fk_wrapper, device
        )

        print(f"Cartesian MSE: {cart_mse:.6e}")

        # Generate the scatter plot (Joint vs Cartesian)
        plot_utils.plot_scatter_analysis(
            preds,       # Joint Prediction
            y_test_full, # Joint Target
            dx_achieved, # Cartesian Prediction (Achieved)
            dx_target,   # Cartesian Target
            save_path=f"{file_prefix}_final_scatter.png"
        )
        print(f"Scatter plot saved to: {file_prefix}_R2-{r2}_CMSE-{cart_mse}_final_scatter.png")
    else:
        print("\nSkipping Cartesian verification (No FK model provided).")

if __name__ == "__main__":
    main()
