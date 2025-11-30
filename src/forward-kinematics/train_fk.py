#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import sys
import os
import argparse
import itertools
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# --- Import Utils (Dynamic Path Setup) ---
current_dir = Path(__file__).resolve().parent
utils_path = current_dir.parent / 'utils'
sys.path.append(str(utils_path))

try:
    import data_utils
    import plot_utils
except ImportError:
    print("Error: Could not import data_utils or plot_utils. Check your folder structure.")
    sys.exit(1)

# ==========================================
#        CANONICAL MODEL DEFINITION
# ==========================================

class FKModel(nn.Module):
    """
    The Forward Kinematics Network: f(q) -> x
    """
    def __init__(self, input_dim, output_dim, num_layers, hidden_dim, activation_name):
        super(FKModel, self).__init__()
        layers = []

        # Resolve activation
        if activation_name == 'relu': act_fn = nn.ReLU
        elif activation_name == 'tanh': act_fn = nn.Tanh
        else: raise ValueError(f"Unknown activation: {activation_name}")

        # Input
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(act_fn())

        # Hidden
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_fn())

        # Output (No activation for regression)
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class ScaledFKWrapper(nn.Module):
    """
    Wraps the FK model to handle normalization internally.
    Input: Real Radians -> Output: Real Meters
    """
    def __init__(self, raw_model, scalers, device):
        super(ScaledFKWrapper, self).__init__()
        self.raw_model = raw_model
        self.device = device

        # Extract scalers robustly
        x_mean = scalers.get('x_mean', scalers.get('X_mean'))
        x_scale = scalers.get('x_scale', scalers.get('X_scale'))
        y_mean = scalers.get('y_mean')
        y_scale = scalers.get('y_scale')

        self.register_buffer('q_mean', torch.tensor(x_mean, dtype=torch.float32))
        self.register_buffer('q_scale', torch.tensor(x_scale, dtype=torch.float32))
        self.register_buffer('pos_mean', torch.tensor(y_mean, dtype=torch.float32))
        self.register_buffer('pos_scale', torch.tensor(y_scale, dtype=torch.float32))

    def forward(self, q_raw):
        q_norm = (q_raw - self.q_mean) / self.q_scale
        pos_norm = self.raw_model(q_norm)
        pos_real = (pos_norm * self.pos_scale) + self.pos_mean
        return pos_real

def load_fk_model(path, device):
    """
    Standard way to load the FK model from any script.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"FK Model not found at: {path}")

    # FIX: weights_only=False allows loading numpy arrays (scalers) stored in the checkpoint
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint['config']

    raw_model = FKModel(
        input_dim=config['input_dim'],
        output_dim=config['output_dim'],
        num_layers=config['num_layers'],
        hidden_dim=config['hidden_dim'],
        activation_name=config['activation_name']
    ).to(device)

    raw_model.load_state_dict(checkpoint['model_state_dict'])
    raw_model.eval()

    return ScaledFKWrapper(raw_model, checkpoint['scalers'], device)

# ==========================================
#            MAIN (GRID SEARCH)
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Train Forward Kinematics Model f(q)=x")
    parser.add_argument('train_csv', help='Path to training dataset')
    parser.add_argument('test_csv', help='Path to testing dataset')
    args = parser.parse_args()

    device = data_utils.get_device()
    print(f"Using device: {device}")

    # 1. Load Data
    print(f"Loading Train: {args.train_csv}")
    df_train = pd.read_csv(args.train_csv)
    q_cols, _, pos_cols, _, dim_str = data_utils.parse_columns(df_train)

    X_train = df_train[q_cols].values.astype(np.float32)
    y_train = df_train[pos_cols].values.astype(np.float32)

    print(f"Loading Test: {args.test_csv}")
    df_test = pd.read_csv(args.test_csv)
    q_cols_test, _, pos_cols_test, _, _ = data_utils.parse_columns(df_test)
    if q_cols != q_cols_test:
        print("Error: Train/Test dimension mismatch.")
        sys.exit(1)

    X_test = df_test[q_cols].values.astype(np.float32)
    y_test = df_test[pos_cols].values.astype(np.float32)

    # 2. Grid Search Configuration
    #
    """
    param_grid = {
        'layers': [3, 4, 5],
        'hidden_dim': [32, 64, 128],
        'lr': [0.001, 0.005],
        'activation': ['tanh', 'relu'],
        'epochs': [50, 100],
        'batch_size': [32, 64],
        'patience': [10]
    }
    """
    param_grid = {
        'layers': [3, 5],
        'hidden_dim': [32, 64],
        'lr': [0.001, 0.005],
        'activation': ['tanh', 'relu'],
        'epochs': [50],
        'batch_size': [32],
        'patience': [10]
    }

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"\n--- Phase 1: Grid Search ({len(combinations)} configs) ---")
    kf = KFold(n_splits=3, shuffle=True, random_state=42)

    results = []

    for idx, params in enumerate(combinations):
        print(f"\nConfig [{idx+1}/{len(combinations)}]: {params}")
        fold_r2s = []

        for train_idx, val_idx in kf.split(X_train):
            X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
            y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]

            scaler_X = StandardScaler().fit(X_cv_train)
            scaler_y = StandardScaler().fit(y_cv_train)

            X_tr_s = scaler_X.transform(X_cv_train)
            y_tr_s = scaler_y.transform(y_cv_train)
            X_val_s = scaler_X.transform(X_cv_val)
            y_val_s = scaler_y.transform(y_cv_val)

            loader_tr = data_utils.create_loader(X_tr_s, y_tr_s, batch_size=params['batch_size'], shuffle=True)
            loader_val = data_utils.create_loader(X_val_s, y_val_s, batch_size=params['batch_size'])

            model = FKModel(
                input_dim=len(q_cols),
                output_dim=len(pos_cols),
                num_layers=params['layers'],
                hidden_dim=params['hidden_dim'],
                activation_name=params['activation']
            ).to(device)

            optimizer = optim.Adam(model.parameters(), lr=params['lr'])
            criterion = nn.MSELoss()
            stopper = data_utils.EarlyStopping(patience=params['patience'])

            for epoch in range(params['epochs']):
                data_utils.train_epoch(model, loader_tr, criterion, optimizer, device)
                val_loss, _ = data_utils.evaluate(model, loader_val, criterion, device)
                stopper(val_loss)
                if stopper.early_stop:
                    break

            _, r2 = data_utils.evaluate(model, loader_val, criterion, device)
            fold_r2s.append(r2)

        mean_r2 = np.mean(fold_r2s)
        results.append({**params, 'mean_r2': mean_r2})
        print(f"  -> Mean R2: {mean_r2:.5f}")

    best_config = max(results, key=lambda x: x['mean_r2'])
    print(f"\nBest Config: {best_config}")

    # 5. Final Training
    print("\n--- Phase 2: Final Training ---")

    final_scaler_X = StandardScaler().fit(X_train)
    final_scaler_Y = StandardScaler().fit(y_train)

    X_train_s = final_scaler_X.transform(X_train)
    y_train_s = final_scaler_Y.transform(y_train)
    X_test_s = final_scaler_X.transform(X_test)
    y_test_s = final_scaler_Y.transform(y_test)

    train_loader = data_utils.create_loader(X_train_s, y_train_s, batch_size=best_config['batch_size'], shuffle=True)
    test_loader = data_utils.create_loader(X_test_s, y_test_s, batch_size=best_config['batch_size'])

    model = FKModel(
        input_dim=len(q_cols),
        output_dim=len(pos_cols),
        num_layers=best_config['layers'],
        hidden_dim=best_config['hidden_dim'],
        activation_name=best_config['activation']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=best_config['lr'])
    criterion = nn.MSELoss()
    stopper = data_utils.EarlyStopping(patience=best_config['patience'])

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(best_config['epochs']):
        t_loss = data_utils.train_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, _ = data_utils.evaluate(model, test_loader, criterion, device)

        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)

        stopper(v_loss)
        if stopper.early_stop:
            print(f"Early stopping at epoch {epoch}")
            break

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss {t_loss:.6f}")

    # Save
    save_path = f"best_fk_model_{dim_str}D.pth"
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': {
            'input_dim': len(q_cols),
            'output_dim': len(pos_cols),
            'num_layers': best_config['layers'],
            'hidden_dim': best_config['hidden_dim'],
            'activation_name': best_config['activation']
        },
        'scalers': {
            'x_mean': final_scaler_X.mean_, 'x_scale': final_scaler_X.scale_,
            'y_mean': final_scaler_Y.mean_, 'y_scale': final_scaler_Y.scale_
        }
    }
    torch.save(checkpoint, save_path)
    print(f"Saved to {save_path}")

    # Plot
    plot_utils.plot_learning_curve_with_std(
        np.array(history['train_loss']), np.zeros_like(history['train_loss']),
        np.array(history['val_loss']), np.zeros_like(history['val_loss']),
        filename=f"fk_training_curve_{dim_str}.png",
        config=best_config
    )

if __name__ == "__main__":
    main()
