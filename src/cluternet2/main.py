import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import os
from pathlib import Path
import sys
# --- Import Utils ---
utils_path = Path(__file__).resolve().parent.parent / 'utils'
sys.path.append(str(utils_path))

import data_utils
import plot_utils

# ==========================================
# 0. Configuration
# ==========================================

IK_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 0.001,
    'n_layers': 5,
    'hidden_units': 64,
    'activation': 'tanh',
    'lambda_reg': 10.0,
    'cv_splits': 5,
    'early_stopping': 10
}

# ==========================================
# 1. Model Definitions
# ==========================================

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

class ScaledFKWrapper(nn.Module):
    def __init__(self, raw_model, scalers, device):
        super(ScaledFKWrapper, self).__init__()
        self.raw_model = raw_model
        self.device = device
        # Handle capitalization variance in scaler keys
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

class IKModel(nn.Module):
    def __init__(self, input_dim, output_dim, config=IK_CONFIG):
        super(IKModel, self).__init__()
        layers = []
        def get_activation():
            return nn.ReLU() if config['activation'] == 'relu' else nn.Tanh()

        layers.append(nn.Linear(input_dim, config['hidden_units']))
        layers.append(get_activation())
        for _ in range(config['n_layers'] - 1):
            layers.append(nn.Linear(config['hidden_units'], config['hidden_units']))
            layers.append(get_activation())
        layers.append(nn.Linear(config['hidden_units'], output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. Physics-Informed Loss
# ==========================================

def physics_informed_loss(dq_pred_scaled, dq_target_scaled, q_current_real, x_current_real, dx_target_real, fk_wrapper, ik_y_scaler, lambda_reg=1.0):
    loss_supervised = nn.MSELoss()(dq_pred_scaled, dq_target_scaled)

    y_mean = torch.tensor(ik_y_scaler.mean_, dtype=torch.float32).to(dq_pred_scaled.device)
    y_scale = torch.tensor(ik_y_scaler.scale_, dtype=torch.float32).to(dq_pred_scaled.device)

    dq_pred_real = (dq_pred_scaled * y_scale) + y_mean
    q_next_pred = q_current_real + dq_pred_real
    x_next_pred = fk_wrapper(q_next_pred)
    x_next_target = x_current_real + dx_target_real

    loss_physics = nn.MSELoss()(x_next_pred, x_next_target)
    total_loss = loss_supervised + (lambda_reg * loss_physics)
    return total_loss, loss_supervised, loss_physics

# ==========================================
# 3. Helpers
# ==========================================

def prepare_tensors_with_scaler(df, x_cols, q_cols, dx_cols, dq_cols, x_scaler=None, y_scaler=None, fit=False):
    X_raw = df[x_cols + q_cols + dx_cols].values.astype(np.float32)
    y_raw = df[dq_cols].values.astype(np.float32)
    q_real = df[q_cols].values.astype(np.float32)
    x_real = df[x_cols].values.astype(np.float32)
    dx_real = df[dx_cols].values.astype(np.float32)

    if fit:
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_scaled = x_scaler.fit_transform(X_raw)
        y_scaled = y_scaler.fit_transform(y_raw)
    else:
        X_scaled = x_scaler.transform(X_raw)
        y_scaled = y_scaler.transform(y_raw)

    dataset = TensorDataset(
        torch.tensor(X_scaled), torch.tensor(y_scaled),
        torch.tensor(q_real), torch.tensor(x_real), torch.tensor(dx_real)
    )
    return dataset, x_scaler, y_scaler

def train_one_epoch(model, optimizer, fk_wrapper, dataloader, device, y_scaler, lambda_reg):
    model.train()
    total_loss = 0
    for batch in dataloader:
        inputs_sc, targets_sc, q_real, x_real, dx_real = [b.to(device) for b in batch]
        optimizer.zero_grad()
        dq_pred_sc = model(inputs_sc)
        loss, _, _ = physics_informed_loss(dq_pred_sc, targets_sc, q_real, x_real, dx_real, fk_wrapper, y_scaler, lambda_reg)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate_fold(model, dataloader, device, y_scaler, fk_wrapper):
    model.eval()
    all_preds_real = []
    all_targets_real = []
    all_x_preds = []
    all_x_targets = []

    with torch.no_grad():
        for batch in dataloader:
            inputs_sc, targets_sc, q_real, x_real, dx_real = [b.to(device) for b in batch]
            dq_pred_sc = model(inputs_sc)

            dq_pred_sc_np = dq_pred_sc.cpu().numpy()
            dq_targets_sc_np = targets_sc.cpu().numpy()
            dq_pred_real = y_scaler.inverse_transform(dq_pred_sc_np)
            dq_targets_real = y_scaler.inverse_transform(dq_targets_sc_np)

            all_preds_real.append(dq_pred_real)
            all_targets_real.append(dq_targets_real)

            # Physics Check
            y_mean = torch.tensor(y_scaler.mean_, dtype=torch.float32).to(device)
            y_scale = torch.tensor(y_scaler.scale_, dtype=torch.float32).to(device)
            dq_pred_real_tensor = (dq_pred_sc * y_scale) + y_mean
            q_next_pred = q_real + dq_pred_real_tensor
            x_next_pred = fk_wrapper(q_next_pred)
            all_x_preds.append(x_next_pred.cpu().numpy())
            all_x_targets.append(x_real.cpu().numpy() + dx_real.cpu().numpy())

    all_preds_real = np.concatenate(all_preds_real, axis=0)
    all_targets_real = np.concatenate(all_targets_real, axis=0)
    joint_r2 = r2_score(all_targets_real, all_preds_real)

    all_x_preds = np.concatenate(all_x_preds, axis=0)
    all_x_targets = np.concatenate(all_x_targets, axis=0)
    cart_mse = np.mean((all_x_preds - all_x_targets)**2)
    return 0, joint_r2, cart_mse

# ==========================================
# 4. Main
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train_csv')
    parser.add_argument('test_csv')
    parser.add_argument('fk_model', help="Path to best_fk_model.pth")
    parser.add_argument('-fill', type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Data
    df_train = pd.read_csv(args.train_csv)
    df_test = pd.read_csv(args.test_csv)

    # Use Merged Data Utils Wrapper
    q_cols, dq_cols = data_utils.get_joint_columns(df_train)
    x_cols, dx_cols = data_utils.get_cartesian_columns(df_train)

    n_joints = len(q_cols)
    d_cartesian = len(x_cols)
    is_3d = (d_cartesian == 3)

    # 2. Load FK Model
    print(f"Loading FK Model from {args.fk_model}...")
    checkpoint = torch.load(args.fk_model, map_location=device, weights_only=False)
    config = checkpoint['config']
    raw_fk_net = FKModel(config['input_dim'], config['output_dim'], config['num_layers'], config['hidden_dim'], config['activation_name']).to(device)
    raw_fk_net.load_state_dict(checkpoint['model_state_dict'])
    raw_fk_net.eval()
    for p in raw_fk_net.parameters(): p.requires_grad = False

    fk_wrapper = ScaledFKWrapper(raw_fk_net, checkpoint['scalers'], device)

    # 3. Partition & Augment
    train_partitions = data_utils.partition_dataset(df_train, q_cols)
    if args.fill > 0:
        print(f"Augmenting partitions (min {args.fill})...")
        train_partitions = data_utils.fill_partitions(train_partitions, args.fill, fk_wrapper, n_joints, is_3d, device)

    input_dim = d_cartesian + n_joints + d_cartesian
    output_dim = n_joints

    # 4. Cross Validation
    print("\n--- Starting Cross-Validation Analysis ---")
    cv_results_global = {}

    def run_cv(df_part):
        kf = KFold(n_splits=IK_CONFIG['cv_splits'], shuffle=True, random_state=42)
        r2s, cmses = [], []
        for tr_idx, val_idx in kf.split(df_part):
            tr_ds, x_sc, y_sc = prepare_tensors_with_scaler(df_part.iloc[tr_idx], x_cols, q_cols, dx_cols, dq_cols, fit=True)
            val_ds, _, _ = prepare_tensors_with_scaler(df_part.iloc[val_idx], x_cols, q_cols, dx_cols, dq_cols, x_scaler=x_sc, y_scaler=y_sc, fit=False)
            tr_ldr = DataLoader(tr_ds, batch_size=32, shuffle=True)
            val_ldr = DataLoader(val_ds, batch_size=32)

            model = IKModel(input_dim, output_dim).to(device)
            optim = torch.optim.Adam(model.parameters(), lr=0.001)
            for _ in range(IK_CONFIG['epochs']):
                train_one_epoch(model, optim, fk_wrapper, tr_ldr, device, y_sc, 2.0)

            _, r2, cmse = evaluate_fold(model, val_ldr, device, y_sc, fk_wrapper)
            r2s.append(r2); cmses.append(cmse)
        return {'r2_mean': np.mean(r2s), 'cart_mse_mean': np.mean(cmses), 'mse_mean': 0.0}

    for mask, df_part in train_partitions.items():
        if len(df_part) < 10: continue
        stats = run_cv(df_part)
        cv_results_global[mask] = stats
        print(f"Mask {mask}: R2={stats['r2_mean']:.4f}, PhysMSE={stats['cart_mse_mean']:.6f}")

    if cv_results_global:
        plot_utils.plot_cv_results(cv_results_global)

    # 5. Final Training & Saving
    print("\n--- Final Training & Saving ---")
    final_models = {}
    final_scalers = {}

    for mask, df_part in train_partitions.items():
        if len(df_part) == 0: continue
        tr_ds, x_sc, y_sc = prepare_tensors_with_scaler(df_part, x_cols, q_cols, dx_cols, dq_cols, fit=True)
        loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
        model = IKModel(input_dim, output_dim).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=0.001)
        for _ in range(IK_CONFIG['epochs']):
            train_one_epoch(model, optim, fk_wrapper, loader, device, y_sc, 2.0)
        final_models[mask] = model
        final_scalers[mask] = (x_sc, y_sc)

    # Global Test
    test_parts = data_utils.partition_dataset(df_test, q_cols)
    all_dq_pred, all_dq_tgt, all_dx_ach, all_dx_tgt = [], [], [], []

    for mask, df_pt in test_parts.items():
        if mask in final_models and len(df_pt) > 0:
            mdl = final_models[mask]
            x_sc, y_sc = final_scalers[mask]
            ts_ds, _, _ = prepare_tensors_with_scaler(df_pt, x_cols, q_cols, dx_cols, dq_cols, x_scaler=x_sc, y_scaler=y_sc, fit=False)
            ldr = DataLoader(ts_ds, batch_size=32, shuffle=False)
            with torch.no_grad():
                for b in ldr:
                    i_sc, t_sc, q_r, x_r, dx_r = [x.to(device) for x in b]
                    dq_p_sc = mdl(i_sc)

                    y_m = torch.tensor(y_sc.mean_, dtype=torch.float32).to(device)
                    y_s = torch.tensor(y_sc.scale_, dtype=torch.float32).to(device)
                    dq_p_r = (dq_p_sc * y_s) + y_m
                    x_p = fk_wrapper(q_r + dq_p_r)

                    all_dq_pred.append(y_sc.inverse_transform(dq_p_sc.cpu().numpy()))
                    all_dq_tgt.append(y_sc.inverse_transform(t_sc.cpu().numpy()))
                    all_dx_ach.append((x_p - x_r).cpu().numpy())
                    all_dx_tgt.append(dx_r.cpu().numpy())

    if all_dq_pred:
        dqp = np.concatenate(all_dq_pred, axis=0)
        dqt = np.concatenate(all_dq_tgt, axis=0)
        dxa = np.concatenate(all_dx_ach, axis=0)
        dxt = np.concatenate(all_dx_tgt, axis=0)

        mse = np.mean((dqp - dqt)**2)
        r2 = r2_score(dqt, dqp)
        print(f"Global Results -> MSE: {mse:.5f}, R2: {r2:.5f}")
        plot_utils.plot_global_results(mse, r2)
        plot_utils.plot_scatter_analysis(dqp, dqt, dxa, dxt)

    # Save Checkpoint
    save_path = "ik_experts_full.pth"
    full_checkpoint = {
        'config': IK_CONFIG, 'input_dim': input_dim, 'output_dim': output_dim,
        'models': {m: k.state_dict() for m, k in final_models.items()},
        'scalers': {m: {'x_mean': v[0].mean_, 'x_scale': v[0].scale_, 'y_mean': v[1].mean_, 'y_scale': v[1].scale_} for m, v in final_scalers.items()}
    }
    torch.save(full_checkpoint, save_path)
    print(f"Saved Unified Model to {save_path}")

if __name__ == "__main__":
    main()
