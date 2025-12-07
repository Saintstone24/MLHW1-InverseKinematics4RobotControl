#!/bin/bash

# ==============================================================================
# NIGHTLY TRAINING SCRIPT
# ==============================================================================
# Behavior:
# 1. Runs sequentially.
# 2. STOPS IMMEDIATELY on error or Ctrl+C (due to set -e).
# 3. Logs progress to console.
# ==============================================================================

set -e  # Exit immediately if a command exits with a non-zero status.

# --- 1. Configuration: Paths ---
# Adjust these if your actual filenames differ!
DATA_DIR="../datasets"
FK_DIR="../forward-kinematics"

# Scripts
SVR_SCRIPT="../svr/gpu-enabled-svr.py"
PT_SCRIPT="../neural-networks/ffn-grid-search.py"
MOE_SCRIPT="../mixture-of-experts/moe_search.py"

# Datasets (Reacher 6)
R6_TRAIN="$DATA_DIR/reacher6_train_2.csv"
R6_TEST="$DATA_DIR/reacher6_test_2.csv"

# Datasets (Reacher 4)
R4_TRAIN="$DATA_DIR/reacher4_train_2.csv"
R4_TEST="$DATA_DIR/reacher4_test_2.csv"

# Datasets (Reacher 3)
R3_TRAIN="$DATA_DIR/reacher3_train_2.csv"
R3_TEST="$DATA_DIR/reacher3_test_2.csv"

# FK Model (Assuming 3D model for both Reacher 6 and 4)
FK_MODEL_3="$FK_DIR/best_fk_model_2DD.pth"
FK_MODEL_4="$FK_DIR/best_fk_model_3DD-4J.pth"
FK_MODEL_6="$FK_DIR/best_fk_model_3DD-6J.pth"

# --- 2. Sanity Checks ---
echo "--- Starting Nightly Run ---"
echo "Checking files..."

if [[ ! -f "$SVR_SCRIPT" ]]; then echo "Error: SVR script not found at $SVR_SCRIPT"; exit 1; fi
if [[ ! -f "$PT_SCRIPT" ]]; then echo "Error: PyTorch script not found at $PT_SCRIPT"; exit 1; fi
if [[ ! -f "$MOE_SCRIPT" ]]; then echo "Error: MoE script not found at $MOE_SCRIPT"; exit 1; fi
if [[ ! -f "$FK_MODEL_3" ]]; then echo "Error: FK Model not found at $FK_MODEL_3. (Did you train it?)"; exit 1; fi
if [[ ! -f "$FK_MODEL_4" ]]; then echo "Error: FK Model not found at $FK_MODEL_4. (Did you train it?)"; exit 1; fi
if [[ ! -f "$FK_MODEL_6" ]]; then echo "Error: FK Model not found at $FK_MODEL_6. (Did you train it?)"; exit 1; fi

echo "All scripts and models found. preparing telegram bot..."
TG_BOT_MSG_PREFIX="[AUGMENTED FEATURES TESTING - DATASETS 2]"

TOKEN="8387134202:AAFXPCZLcsl8U5y0UywV2Xg_sP6DRlt2uAc"
CHAT_ID="723239121"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage \
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX this is a test message: a training script will be run. Follow the topic name to find relevant informations"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

echo "Starting tasks"
echo "---------------------------------------------------"

# --- TASK 1: PyTorch Search on Reacher 3 ---
echo "[1/5] Running SVR Grid search on Reacher 4..."
python3 "$SVR_SCRIPT" "$R4_TRAIN" "$R4_TEST" --fk_model "$FK_MODEL_4"
echo "✓ Task 1 Complete"
echo "---------------------------------------------------"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Training svr on reacher4 finished"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

echo "[1.2/5] Running SVR Grid search on Reacher 6..."
python3 "$SVR_SCRIPT" "$R6_TRAIN" "$R6_TEST" --fk_model "$FK_MODEL_6"
echo "✓ Task 1.2 Complete"
echo "---------------------------------------------------"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Training svr on reacher6 finished"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

# --- TASK 2: PyTorch Search on Reacher 6 ---
echo "[2/5] Running PyTorch Grid Search on Reacher 6..."
python3 "$PT_SCRIPT" "$R6_TRAIN" "$R6_TEST" --fk_model "$FK_MODEL_6"
echo "✓ Task 2 Complete"
echo "---------------------------------------------------"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage \
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Training on reacher6 finished"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true
# --- TASK 3: MoE on Reacher 6 AND Reacher 4 ---
# Note: MoE training is usually faster than grid search, so we do both here.
echo "[3/5] Running Mixture of Experts (Training)..."

echo "   > Subtask 3.1: MoE on Reacher 6"
# Using --fill 500 to ensure robust experts
# python3 "$MOE_SCRIPT" "$R6_TRAIN" "$R6_TEST" "$FK_MODEL_6"

echo "   > Subtask 3.2: MoE on Reacher 4"
# python3 "$MOE_SCRIPT" "$R4_TRAIN" "$R4_TEST" "$FK_MODEL_4"

echo "✓ Task 3 Complete"
echo "---------------------------------------------------"

# --- TASK 4: SVR on Reacher 4 ---
echo "[4/5] Running SVR Grid Search on Reacher 4..."
# python3 "$SVR_SCRIPT" "$R4_TRAIN" "$R4_TEST" --fk_model "$FK_MODEL_4" --jobs 10
echo "✓ Task 4 Complete"
echo "---------------------------------------------------"

# --- TASK 5: PyTorch Search on Reacher 4 ---
echo "[5/5] Running PyTorch Grid Search on Reacher 4"
python3 "$PT_SCRIPT" "$R4_TRAIN" "$R4_TEST" --fk_model "$FK_MODEL_4"
echo "✓ Task 5 Complete"
echo "---------------------------------------------------"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage \
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Training on reacher4 finished"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

echo "[6/5] Running SVR Grid search on Reacher 3..."
python3 "$SVR_SCRIPT" "$R3_TRAIN" "$R3_TEST" --fk_model "$FK_MODEL_3"
echo "✓ Task 1 Complete"
echo "---------------------------------------------------"

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Training svr on reacher3 finished"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

# --- FINALIZE ---
# Organize artifacts automatically at the end
if [[ -f "./organize_files.sh" ]]; then
    echo "Organizing generated artifacts..."
    ./organize_files.sh
fi

curl -s -X POST https://api.telegram.org/bot$TOKEN/sendMessage \
    -d chat_id=$CHAT_ID \
    -d text="$TG_BOT_MSG_PREFIX Closing training script"
    --retry 5 \
    --retry-delay 2 \
    --retry-max-time 20 \
    || true

echo "========================================="
echo "       NIGHTLY RUN SUCCESSFUL            "
echo "========================================="
