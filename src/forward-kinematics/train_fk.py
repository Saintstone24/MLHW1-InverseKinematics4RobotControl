#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import itertools
import sys
import re
import matplotlib.pyplot as plt
import argparse

# Set style for plots
plt.style.use('ggplot')

# --- Model Definition ---
class FKModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers, hidden_dim, activation_name):
        super(FKModel, self).__init__()
        layers = []

        # Resolve activation function
        if activation_name == 'relu':
            act_fn = nn.ReLU
        elif activation_name == 'tanh':
            act_fn = nn.Tanh
        else:
            raise ValueError(f"Unknown activation: {activation_name}")

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(act_fn())

        # Hidden layers
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_fn())

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def parse_columns(df):
    """
    Parses columns to find q and x/y/z.
    Ignores velocities (dq, dx) as we are learning f(q) = x.
    """
    cols = df.columns.tolist()

    # Regex patterns

    q_pattern = re.compile(r'^q\d+$')       # q1, q2...

    # 1. Identify Inputs (q)
    q_cols = sorted([c for c in cols if q_pattern.match(c)])

    # 2. Identify Outputs (x, y, z)
    has_z = 'z' in cols
    if has_z:
        pos_cols = ['x', 'y', 'z']
        dim_str = "3D"
    else:
        pos_cols = ['x', 'y']
        dim_str = "2D"

    # Verify columns exist
    missing_pos = [c for c in pos_cols if c not in cols]
    if missing_pos:
        print(f"Error: Missing expected cartesian columns: {missing_pos}")
        sys.exit(1)

    if not q_cols:
        print("Error: No joint columns (q1, q2...) found.")
        sys.exit(1)

    print(f"   -> Inputs: {q_cols}")
    print(f"   -> Outputs: {pos_cols}")

    return q_cols, pos_cols, dim_str

def load_and_prep_data(filepath):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)

    input_cols, output_cols, dim_str = parse_columns(df)

    X = df[input_cols].values.astype(np.float32)
    y = df[output_cols].values.astype(np.float32)

    return X, y, dim_str, len(input_cols), input_cols, output_cols

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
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
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    total_loss = running_loss / len(loader.dataset)

    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    r2 = r2_score(all_targets, all_preds)

    return total_loss, r2

def main():
    parser = argparse.ArgumentParser(description="Train Forward Kinematics Model f(q)=x")
    parser.add_argument('train_csv', help='Path to training dataset')
    parser.add_argument('test_csv', help='Path to testing dataset')
    args = parser.parse_args()

    print(f"Loading Train: {args.train_csv}")
    X_train, y_train, dim_str, num_joints, _, _ = load_and_prep_data(args.train_csv)

    print(f"Loading Test: {args.test_csv}")
    X_test, y_test, test_dim, test_joints, _, _ = load_and_prep_data(args.test_csv)

    if dim_str != test_dim or num_joints != test_joints:
        print("Error: Dimension mismatch between train and test.")
        sys.exit(1)

    device = get_device()
    print(f"Device: {device}")

    # --- Grid Search Config ---
    param_grid = {
        'layers': [3, 4, 5],
        'lr': [0.001, 0.005],
        'activation': ['tanh', 'relu'] # Tanh is often better for smooth kinematics
    }

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"\n--- Phase 1: Grid Search ({len(combinations)} configs) ---")
    kf = KFold(n_splits=3, shuffle=True, random_state=42)

    results = []

    for params in combinations:
        fold_r2s = []

        # We assume standardization is helpful for NN training
        for train_idx, val_idx in kf.split(X_train):
            X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
            y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]

            scaler_X = StandardScaler().fit(X_cv_train)
            scaler_y = StandardScaler().fit(y_cv_train)

            X_tr_sc = torch.tensor(scaler_X.transform(X_cv_train)).float()
            y_tr_sc = torch.tensor(scaler_y.transform(y_cv_train)).float()
            X_val_sc = torch.tensor(scaler_X.transform(X_cv_val)).float()
            y_val_sc = torch.tensor(scaler_y.transform(y_cv_val)).float()

            loader_tr = DataLoader(TensorDataset(X_tr_sc, y_tr_sc), batch_size=64, shuffle=True)
            loader_val = DataLoader(TensorDataset(X_val_sc, y_val_sc), batch_size=64)

            model = FKModel(num_joints, y_train.shape[1], params['layers'], 64, params['activation']).to(device)
            optimizer = optim.Adam(model.parameters(), lr=params['lr'])
            criterion = nn.MSELoss()

            for _ in range(30): # Short epochs for grid search
                train_epoch(model, loader_tr, criterion, optimizer, device)

            _, r2 = evaluate(model, loader_val, criterion, device)
            fold_r2s.append(r2)

        mean_r2 = np.mean(fold_r2s)
        results.append({**params, 'mean_r2': mean_r2})
        print(f"Config {params} -> R2: {mean_r2:.5f}")

    best_config = max(results, key=lambda x: x['mean_r2'])
    print(f"\nBest Config: {best_config}")

    # --- Final Training ---
    print("\n--- Phase 2: Final Training ---")

    # Final Scalers on full train set
    final_scaler_X = StandardScaler().fit(X_train)
    final_scaler_Y = StandardScaler().fit(y_train)

    X_train_sc = torch.tensor(final_scaler_X.transform(X_train)).float()
    y_train_sc = torch.tensor(final_scaler_Y.transform(y_train)).float()
    X_test_sc = torch.tensor(final_scaler_X.transform(X_test)).float()
    y_test_sc = torch.tensor(final_scaler_Y.transform(y_test)).float()

    train_loader = DataLoader(TensorDataset(X_train_sc, y_train_sc), batch_size=32, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_sc, y_test_sc), batch_size=32)

    model = FKModel(num_joints, y_train.shape[1], best_config['layers'], 64, best_config['activation']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=best_config['lr'])
    criterion = nn.MSELoss()
    epochs = 50

    print(f"Training the following model for {epochs} epochs:\n{model}\n")

    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss {loss:.6f}")

    # Eval
    model.eval()
    with torch.no_grad():
        preds_sc = model(X_test_sc.to(device)).cpu().numpy()

    preds_real = final_scaler_Y.inverse_transform(preds_sc)
    final_r2 = r2_score(y_test, preds_real)
    print(f"Final Test R2: {final_r2:.5f}")
    # Save
    save_path = f"best_fk_model_{dim_str}D_{num_joints}J_DataSet-{args.train_csv}.pth"
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': {
            'input_dim': num_joints,
            'output_dim': y_train.shape[1],
            'num_layers': best_config['layers'],
            'hidden_dim': 64,
            'activation_name': best_config['activation']
        },
        'scalers': {
            'x_mean': final_scaler_X.mean_, 'x_scale': final_scaler_X.scale_,
            'y_mean': final_scaler_Y.mean_, 'y_scale': final_scaler_Y.scale_
        }
    }
    torch.save(checkpoint, save_path)
    print(f"Model and scalers saved to {save_path}")

if __name__ == "__main__":
    main()
