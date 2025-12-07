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
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

import matplotlib
matplotlib.use('Agg')

# --- Import Utils & FK ---
current_dir = Path(__file__).resolve().parent
utils_path = current_dir.parent / 'utils'
fk_path = current_dir.parent / 'forward-kinematics'
sys.path.append(str(utils_path))
sys.path.append(str(fk_path))

try:
    import data_utils
    import plot_utils
    import train_fk
except ImportError:
    print("Error imports.")
    sys.exit(1)

# --- CONFIG ---
MODEL_CONFIG = {
    'layers': 5,
    'units': 64,
    'activation': 'relu',
    'dropout': 0.0,
    'epochs': 80,
    'batch_size': 256,
    'learning_rate': 0.001,
    'k_folds': 5,
    'patience': 15,
    # New Physics Params
    'loss_type': 'mae', # 'mse' or 'mae'
    'lambda_pinn': 1.0  # Weight of physics loss (0.0 to disable)
}

# --- MODEL ---
class FFN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, units, activation, dropout):
        super(FFN, self).__init__()
        layers = []
        act_fn = nn.ReLU() if activation == 'relu' else nn.Tanh()
        layers.append(nn.Linear(input_dim, units))
        layers.append(act_fn)
        if dropout: layers.append(nn.Dropout(dropout))
        for _ in range(hidden_layers):
            layers.append(nn.Linear(units, units))
            layers.append(act_fn)
            if dropout: layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(units, output_dim))
        self.network = nn.Sequential(*layers)
    def forward(self, x): return self.network(x)

def run_cv(X, y, config, device, fk_wrapper, dim_info):
    print(f"Running {config['k_folds']}-Fold CV...")
    kf = KFold(n_splits=config['k_folds'], shuffle=True, random_state=42)

    train_curves, val_curves = [], []

    for fold, (tr_ix, val_ix) in enumerate(kf.split(X)):
        X_tr, X_val = X[tr_ix], X[val_ix]
        y_tr, y_val = y[tr_ix], y[val_ix]

        sc_x, sc_y = StandardScaler(), StandardScaler()
        X_tr_s = sc_x.fit_transform(X_tr)
        y_tr_s = sc_y.fit_transform(y_tr)
        X_val_s = sc_x.transform(X_val)
        y_val_s = sc_y.transform(y_val)

        loader_tr = data_utils.create_loader(X_tr_s, y_tr_s, config['batch_size'], shuffle=True)
        loader_val = data_utils.create_loader(X_val_s, y_val_s, config['batch_size'])

        model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], config['layers'], config['units'], config['activation'], config['dropout']).to(device)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        # Loss Selection
        if config['lambda_pinn'] > 0 and fk_wrapper:
            criterion = data_utils.PhysicsInformedLoss(
                fk_wrapper, scaler_X=sc_x, scaler_y=sc_y,
                lambda_pinn=config['lambda_pinn'],
                base_loss=config['loss_type'],
                dim_info=dim_info, device=device
            )
        else:
            criterion = nn.L1Loss() if config['loss_type'] == 'mae' else nn.MSELoss()

        stopper = data_utils.EarlyStopping(patience=config['patience'])

        fold_t_loss, fold_v_loss = [], []

        for ep in range(config['epochs']):
            t = data_utils.train_epoch(model, loader_tr, criterion, optimizer, device)
            v, _ = data_utils.evaluate(model, loader_val, criterion, device)
            fold_t_loss.append(t)
            fold_v_loss.append(v)

            stopper(v)
            if stopper.early_stop:
                rem = config['epochs'] - (ep + 1)
                # Fill up train and validation loss
                fold_t_loss.extend([t]*rem)
                fold_v_loss.extend([v]*rem)
                break

        train_curves.append(fold_t_loss)
        val_curves.append(fold_v_loss)

    return np.array(train_curves), np.array(val_curves)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('--fk_model', type=str, default=None)
    args = parser.parse_args()

    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)
    q_cols, dq_cols, pos_cols, vel_cols, _ = data_utils.parse_columns(df_train)

    # Physics Loss needs 'standard' mode (needs x)
    if MODEL_CONFIG['lambda_pinn'] > 0:
        print("PINN enabled: Forcing 'standard' feature mode.")
        mode = 'standard'
    else:
        print("1.Standard 2.Reduction 3.Augmentation")
        c = input("Choice: ").strip()
        mode = {'1':'standard','2':'reduction','3':'augmentation'}.get(c, 'standard')

    file_prefix = data_utils.get_filename_prefix(args.train_csv, f"{mode}_single_ffn", df=df_train)

    X_train, _ = data_utils.transform_features(df_train, q_cols, pos_cols, vel_cols, mode)
    y_train = df_train[dq_cols].values.astype(np.float32)
    X_test, _ = data_utils.transform_features(df_test, q_cols, pos_cols, vel_cols, mode)
    y_test = df_test[dq_cols].values.astype(np.float32)

    device = data_utils.get_device()
    fk_wrapper = None
    if args.fk_model:
        fk_wrapper = train_fk.load_fk_model(args.fk_model, device)

    dim_info = {'n_pos': len(pos_cols), 'n_q': len(q_cols)}

    # 1. CV Stability
    t_curves, v_curves = run_cv(X_train, y_train, MODEL_CONFIG, device, fk_wrapper, dim_info)
    plot_utils.plot_learning_curve_with_std(
        np.mean(t_curves, axis=0), np.std(t_curves, axis=0),
        np.mean(v_curves, axis=0), np.std(v_curves, axis=0),
        filename=f"{file_prefix}_cv_stability.png",
        config=MODEL_CONFIG
    )

    # 2. Final Training
    print("\n--- Final Training ---")
    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_tr_s = sc_x.fit_transform(X_train)
    y_tr_s = sc_y.fit_transform(y_train)
    X_ts_s = sc_x.transform(X_test)
    y_ts_s = sc_y.transform(y_test)

    loader_tr = data_utils.create_loader(X_tr_s, y_tr_s, MODEL_CONFIG['batch_size'], shuffle=True)
    loader_ts = data_utils.create_loader(X_ts_s, y_ts_s, MODEL_CONFIG['batch_size'])

    model = FFN(X_tr_s.shape[1], y_tr_s.shape[1], MODEL_CONFIG['layers'], MODEL_CONFIG['units'], MODEL_CONFIG['activation'], MODEL_CONFIG['dropout']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=MODEL_CONFIG['learning_rate'])

    # Loss for Final Training
    if MODEL_CONFIG['lambda_pinn'] > 0 and fk_wrapper:
        criterion = data_utils.PhysicsInformedLoss(
            fk_wrapper, scaler_X=sc_x, scaler_y=sc_y,
            lambda_pinn=MODEL_CONFIG['lambda_pinn'],
            base_loss=MODEL_CONFIG['loss_type'],
            dim_info=dim_info, device=device
        )
    else:
        criterion = nn.L1Loss() if MODEL_CONFIG['loss_type'] == 'mae' else nn.MSELoss()

    stopper = data_utils.EarlyStopping(patience=MODEL_CONFIG['patience'])

    for ep in range(MODEL_CONFIG['epochs']):
        data_utils.train_epoch(model, loader_tr, criterion, optimizer, device)
        v, _ = data_utils.evaluate(model, loader_ts, criterion, device)
        stopper(v)
        if stopper.early_stop:
            print(f"Early stop at {ep}")
            break

    model.eval()
    with torch.no_grad():
        preds_s = model(torch.tensor(X_ts_s, dtype=torch.float32).to(device)).cpu().numpy()
    preds = sc_y.inverse_transform(preds_s)

    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)

    c_mse = 0.0
    dx_achieved = np.zeros_like(y_test)
    if fk_wrapper:
        q_curr = df_test[q_cols].values
        x_curr = df_test[pos_cols].values
        dx_tgt = df_test[vel_cols].values
        c_mse, dx_achieved = data_utils.compute_cartesian_error(preds, q_curr, x_curr, dx_tgt, fk_wrapper, device)

    print(f"Test R2: {r2:.4f} | CartMSE: {c_mse:.2e}")

    if fk_wrapper:
        dx_target = df_test[vel_cols].values
        plot_utils.plot_scatter_analysis(preds, y_test, dx_achieved, dx_target, f"{file_prefix}_final_scatter.png", config=MODEL_CONFIG)

if __name__ == "__main__":
    main()
