#!/bin/bash
# =============================================================================
# MACE Sequential Active Learning Training Script
#
# USAGE:
#   bash train_active_learning.sh
#
# BEFORE RUNNING:
#   1. Set ROUND to the current active learning round number
#   2. Confirm FOUNDATION points to the correct base model
#      - Round 1: use the mace-mp foundation
#      - Round 2+: use the final.model from the previous round
#   3. Confirm EVAL_CONFIGS points to your held-out validation set
#
# WHAT THIS SCRIPT DOES:
#   Step 1 — Pre-flight checks  (files exist, GPU visible)
#   Step 2 — mace_run_train     (fine-tune from foundation or previous round)
#   Step 3 — mace_select_head   (extract the fine-tuned head as a standalone model)
#   Step 4 — mace_eval_configs  (evaluate on held-out validation set)
#   Step 5 — plot_parity.py     (energy + force parity plots)
#   Step 6 — Print next-round instructions
#
# OUTPUT FILES (all stamped with round + timestamp):
#   mace_V{ROUND}_active_learning.model        raw multi-head model from training
#   mace_V{ROUND}_active_learning_final.model  extracted single-head model (use this)
#   results_V{ROUND}_{timestamp}.xyz        evaluation predictions
#   plot_V{ROUND}_{timestamp}_*.png         parity plots
#   train_V{ROUND}_{timestamp}.log          full training stdout/stderr
#   training_summary_{timestamp}.log        high-level progress log
#   training_errors_{timestamp}.log         errors only
# =============================================================================
# DERIVED PATHS — do not edit
# =============================================================================

timestamp=$(date +%Y%m%d_%H%M)
SUMMARY_LOG="training_summary_${timestamp}.log"
ERROR_LOG="training_errors_${timestamp}.log"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

log_info() {
    echo "[INFO]    $(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$SUMMARY_LOG"
}

log_error() {
    # Usage: log_error CONTEXT STEP "message"
    echo "[ERROR]   $(date '+%Y-%m-%d %H:%M:%S') | $1 | $2 | $3" \
        | tee -a "$ERROR_LOG" | tee -a "$SUMMARY_LOG"
}

log_summary() {
    # Usage: log_summary STATUS "message"
    echo "[SUMMARY] $(date '+%Y-%m-%d %H:%M:%S') | Status: $1 | $2" \
        | tee -a "$SUMMARY_LOG"
}

check_file() {
    # Usage: check_file "path" "CONTEXT" "STEP"
    # Exits the script on failure — use for required files only.
    local file=$1 ctx=$2 step=$3
    if [[ ! -f "$file" ]]; then
        log_error "$ctx" "$step" "Required file not found: $file"
        exit 1
    fi
    if [[ ! -s "$file" ]]; then
        log_error "$ctx" "$step" "File exists but is empty: $file"
        exit 1
    fi
}

section() {
    echo ""
    echo "======================================================================="
    echo "  $*"
    echo "======================================================================="
}

# =============================================================================
# CONFIGURATION — edit these before each round
# =============================================================================
ROUND=""
FOUNDATION=""
TRAINING_PATH=""
RESTART="false"
# 2. Parse command line arguments (e.g., bash train_active.sh --round 1)
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --round)
            ROUND="$2"
            shift 2 # Past the flag and its value
            ;;
        --foundation)
            FOUNDATION="$2"
            shift 2 # Past the flag and its value
            ;;
        --training)
            TRAINING_PATH="$2"
            shift 2 
            ;;
        --restart)
            RESTART=true
            shift 1
            ;;
        -h|--help)
            echo "Usage: $0 --round [number] --foundation [path] --training [path] --restart [restart.pt file]"
            exit 0
            ;;
        *) # Catch-all for unknown arguments
            echo "Error: Unknown option $1"
            echo "Usage: $0 --round [number] --foundation [path] --training [path] --restart [restart.pt file]"
            exit 1
            ;;
    esac
done

if [[ -z "$ROUND" ]]; then
    echo "Error: --round parameter is required."
    exit 1
fi

# Set up derived paths and filenames based on the round number and timestamp
MODEL_NAME="mace_V${ROUND}_active_learning"
SWA_MODEL="${MODEL_NAME}_stagetwo.model"
FINAL_MODEL="${MODEL_NAME}_final.model"
TRAIN_LOG="train_V${ROUND}_${timestamp}.log"
EVAL_OUTPUT="results/results_V${ROUND}_${timestamp}.xyz"
PLOT_PREFIX="plot_V${ROUND}_${timestamp}"

# 3. Dynamic Foundation Model Selection
# Logic: If Round 1, use base mace-mp. If Round > 1, use 'final.model' from Round-1
if [[ -z "$FOUNDATION" ]]; then
    if [[ "$ROUND" -eq 1 ]]; then
        FOUNDATION="${MACE_FOUNDATION_MODEL}" 
        log_info "Round 1: Using Foundational MACE-MP model."
    else
        PREV_ROUND=$((ROUND - 1))
        FOUNDATION="mace_V${PREV_ROUND}_active_learning_final.model"
        
        if [ ! -f "$FOUNDATION" ]; then
            log_error "CONFIG" "foundation check" "Previous model $FOUNDATION not found! Did Round $PREV_ROUND finish?"
            exit 1
        fi
        log_info "Round $ROUND: Fine-tuning from previous model: $FOUNDATION"
    fi
else
    log_info "User provided explicit foundation model: $FOUNDATION"
fi

if [[ "$RESTART" == "true" ]]; then
    log_info "Restart flag enabled: Will append '--restart_latest' to mace_run_train."
fi

if [[ -z "$TRAINING_PATH" ]]; then
    TRAINING_PATH="${MACE_TRAINING_PATH}"
fi

# Held-out validation set — a fixed set of DFT-labelled frames NOT used in
# training, used to track model quality across rounds.
# If you don't have one yet, point this at master_train_pool.xyz as a proxy
# and create a proper held-out set after round 1.
EVAL_CONFIGS="${EVAL_CONFIGS}"

# Training hyperparameters
DISTRIBUTED="${DISTRIBUTED:-True}"  # Set to False for single-GPU training
NUM_GPUS="${NUM_GPUS:-2}"
LOSS="${LOSS}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-0.0001}"
MAX_EPOCHS="${MAX_EPOCHS:-150}"
SWA_START="${SWA_START:-100}"
PATIENCE="${PATIENCE:-30}"
R_MAX="${R_MAX:-5.0}"
NUM_SAMPLES_PT="${NUM_SAMPLES_PT:-1000}"   # Materials Project frames to mix in during multi-head training
FLOAT_TYPE="${FLOAT_TYPE:-float64}"

# Weights
FORCES_WEIGHT="${FORCES_WEIGHT:-1000}"
ENERGY_WEIGHT="${ENERGY_WEIGHT:-1}"
STRESS_WEIGHT="${STRESS_WEIGHT:-1}"
# SWA weights
SWA="${SWA:-False}"
SWA_LR="${SWA_LR:-0.00005}"
FORCES_SWA="${FORCES_SWA:-1000}"
ENERGY_SWA="${ENERGY_SWA:-10}"
STRESS_SWA="${STRESS_SWA:-10}"

# Elements present across ALL your systems (atomic numbers)
# Load JSON E0 values
# JSON_FILE="E0_values.json"
JSON_FILE=$(python3 -c "from configs.constants import E0_JSON; print(E0_JSON)")
CONFIG_TYPE_WEIGHTS=$(python3 -c "
import json
from configs.constants import CONFIG_TYPE_WEIGHTS_JSON
print(json.dumps(json.load(open(CONFIG_TYPE_WEIGHTS_JSON))))
")
export CONFIG_TYPE_WEIGHTS

# Extract ATOMIC_NUMBERS using inline Python
if [[ "${USE_HEADS,,}" == "true" ]]; then
ATOMIC_NUMBERS=$(FOUNDATION="$FOUNDATION" python3 - <<'EOF' | tail -n 1
import os, torch
m = torch.load(os.environ["FOUNDATION"], map_location="cpu", weights_only=False)
print([int(z) for z in m.atomic_numbers])
EOF
)
else
ATOMIC_NUMBERS=$(python3 -c "
import json
data = json.load(open('$JSON_FILE'))
print([int(k) for k in data.keys() if k != 'Atomic Number'])
")
fi
[[ -n "$ATOMIC_NUMBERS" ]] || { echo "ATOMIC_NUMBERS is empty"; exit 1; }

# Extract E0_VALUES formatted as a dictionary string
E0_VALUES=$(python3 -c "
import json
data = json.load(open('$JSON_FILE'))
e0 = {int(k): v for k, v in data.items() if k != 'Atomic Number'}
print(e0)
")

echo

# Path to parity plot script
PARITY_SCRIPT="${MACE_PATH}/analysis/plot_parity.py"

# =============================================================================
# STEP 1 — Pre-flight checks
# =============================================================================

section "STEP 1 — Pre-flight checks  (Round ${ROUND})"

log_info "===== MACE Training Run Started: $timestamp ====="
log_info "Round            : $ROUND"
log_info "Foundation model : $FOUNDATION"
log_info "Training data    : $TRAINING_PATH"
log_info "Eval configs     : $EVAL_CONFIGS"
log_info "Output model     : $FINAL_MODEL"

check_file "$FOUNDATION"    "PREFLIGHT" "foundation model"
check_file "$TRAINING_PATH" "PREFLIGHT" "training data"

# Warn (don't abort) if eval set is missing — eval is non-fatal
if [[ ! -f "$EVAL_CONFIGS" ]]; then
    log_error "PREFLIGHT" "eval configs" \
        "$EVAL_CONFIGS not found — eval + parity plots will be skipped"
    SKIP_EVAL=true
else
    SKIP_EVAL=false
fi

# Check GPU is visible
if ! nvidia-smi &>/dev/null; then
    log_error "PREFLIGHT" "GPU check" \
        "nvidia-smi failed — training will fall back to CPU (very slow)"
fi

log_info "Pre-flight passed."

# =============================================================================
# STEP 2 — Training
# =============================================================================

section "STEP 2 — mace_run_train"
log_info "Starting training. Full output → $TRAIN_LOG"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

section "Begin Training"

STAGE_TWO_FLAGS=()
if [[ "${SWA,,}" == "true" ]]; then
    STAGE_TWO_FLAGS=(--start_swa "$SWA_START" \
    --swa_lr="$SWA_LR" \
    --swa_energy_weight="$ENERGY_SWA" \
    --swa_forces_weight="$FORCES_SWA" \
    --swa_stress_weight="$STRESS_SWA" )
fi
RESTART_FLAG=()
[[ "$RESTART" == "true" ]] && RESTART_FLAG=(--restart_latest)

echo "=== Pre-filtering Materials Project replay data for pretraining ==="
HEADS_ARGUMENTS=()
if [[ "${USE_HEADS}" == "true" ]]; then
    mace_finetuning_select --configs_pt="$HOME/.cache/mace/mp_traj_combinedxyz" \
        --configs_ft="$TRAINING_PATH" \
        --num_samples="$NUM_SAMPLES_PT" \
        --subselect=random \
        --filtering_type=none \
        --output=filtered_mp_replay.xyz \
        --device=cuda --default_dtype="$FLOAT_TYPE" --seed=421 \
        --disallow_random_padding \
        || { log_error "REPLAY" "mace_finetuning_select" "selection failed"; exit 1; }

cp filtered_mp_replay.xyz filtered_mp_replay_raw.xyz
ATOMIC_NUMBERS="$ATOMIC_NUMBERS" python3 - <<'EOF' || { log_error "REPLAY" "element filter" "too many replay frames outside element table"; exit 1; }
import ast, os, sys
from ase.io import read, write
allowed = set(ast.literal_eval(os.environ["ATOMIC_NUMBERS"]))
frames = read("filtered_mp_replay_raw.xyz", ":")
keep = [a for a in frames if set(a.numbers) <= allowed]
dropped = len(frames) - len(keep)
missing = sorted({int(z) for a in frames for z in a.numbers} - allowed)
print(f"{len(frames)} replay frames, dropping {dropped} (elements outside table: {missing})")
if dropped > 0.05 * len(frames):
    sys.exit(1)
keep[0].get_potential_energy(); keep[0].get_forces()   # labels survived the rewrite
write("filtered_mp_replay.xyz", keep)
print(f"kept {len(keep)} frames")
EOF

    HEADS_STR=$(python3 helpers/make_heads.py "$TRAINING_PATH" filtered_mp_replay.xyz "$E0_JSON" "$FOUNDATION" all) \
        || { log_error "HEADS" "make_heads.py" "failed to build heads string"; exit 1; }
    [[ -n "$HEADS_STR" ]] || { log_error "HEADS" "make_heads.py" "empty heads string"; exit 1; }    
    HEADS_ARGUMENTS=(--foundation_head=Default \
        --heads="$HEADS_STR")
    printf "Using multi-head training with the following heads:\n%s\n" "$HEADS_STR"
    echo "n_elements=$(python3 -c "print(len($ATOMIC_NUMBERS))")"
    echo "ATOMIC_NUMBERS=$ATOMIC_NUMBERS"
    echo "E0_VALUES=$E0_VALUES"
else
    HEADS_ARGUMENTS=(--energy_key="REF_energy" \
      --forces_key="REF_forces" \
      --stress_key="REF_stress" \
      --E0s="$E0_VALUES" \
      --pt_train_file=mp \
      --num_samples_pt="$NUM_SAMPLES_PT" \
      --train_file="$TRAINING_PATH" \
      --valid_fraction="$VALIDATION_FRACTION" \
      --test_file="$EVAL_CONFIGS" )
fi

# Locate run_train.py dynamically via Python
#RUN_TRAIN_SCRIPT=$(python3 -c "import mace.cli.run_train as rt; print(rt.__file__)")
if [[ "${DISTRIBUTED,,}" == "true" ]]; then
    log_info "Launching distributed training across ${NUM_GPUS} GPUs..."
    
    torchrun --standalone --nnodes=1 --nproc_per_node="${NUM_GPUS}" \
        "$(which mace_run_train)" \
        --distributed \
        --name="$MODEL_NAME" \
        "${HEADS_ARGUMENTS[@]}" \
        --foundation_model="$FOUNDATION" \
        --default_dtype="$FLOAT_TYPE" \
        --config_type_weights "$CONFIG_TYPE_WEIGHTS" \
        --atomic_numbers="$ATOMIC_NUMBERS" \
        --model="MACE" \
        --loss="$LOSS" \
        --forces_weight="$FORCES_WEIGHT" \
        --energy_weight="$ENERGY_WEIGHT" \
        --stress_weight="$STRESS_WEIGHT" \
        --r_max="$R_MAX" \
        --batch_size="$BATCH_SIZE" \
        --valid_batch_size="$BATCH_SIZE" \
        --lr="$LR" \
        --scheduler="ReduceLROnPlateau" \
        --max_num_epochs="$MAX_EPOCHS" \
        --patience="$PATIENCE" \
        "${STAGE_TWO_FLAGS[@]}" \
        --multiheads_finetuning=True \
        --ema \
        --ema_decay=0.99 \
        --pin_memory=True \
        --device=cuda \
        --seed 421 \
        "${RESTART_FLAG[@]}" 2>&1 | tee -a "$TRAIN_LOG"
else
    log_info "Launching single-GPU training..."

    mace_run_train \
        --name="$MODEL_NAME" \
        "${HEADS_ARGUMENTS[@]}" \
        --foundation_model="$FOUNDATION" \
        --default_dtype="$FLOAT_TYPE" \
        --config_type_weights "$CONFIG_TYPE_WEIGHTS" \
        --atomic_numbers="$ATOMIC_NUMBERS" \
        --model="MACE" \
        --loss="$LOSS" \
        --forces_weight="$FORCES_WEIGHT" \
        --energy_weight="$ENERGY_WEIGHT" \
        --stress_weight="$STRESS_WEIGHT" \
        --r_max="$R_MAX" \
        --batch_size="$BATCH_SIZE" \
        --valid_batch_size="$BATCH_SIZE" \
        --lr="$LR" \
        --scheduler="ReduceLROnPlateau" \
        --max_num_epochs="$MAX_EPOCHS" \
        --patience="$PATIENCE" \
        "${STAGE_TWO_FLAGS[@]}" \
        --multiheads_finetuning=True \
        --ema \
        --ema_decay=0.99 \
        --pin_memory=True \
        --device=cuda \
        --seed 421 \
        "${RESTART_FLAG[@]}" 2>&1 | tee -a "$TRAIN_LOG"
fi

train_exit=${PIPESTATUS[0]}

if [[ $train_exit -ne 0 ]]; then
    log_error "TRAINING" "mace_run_train" \
        "Training failed (exit $train_exit). Check $TRAIN_LOG"
    exit 1
fi

if [[ "${SWA,,}" == "true" ]]; then SWA_MODEL="${MODEL_NAME}_stagetwo.model"; else SWA_MODEL="${MODEL_NAME}.model"; fi
check_file "$SWA_MODEL" "TRAINING" "post-training model check"
log_info "Training completed. Model saved: $SWA_MODEL"

# =============================================================================
# STEP 3 — Head extraction
# =============================================================================

section "STEP 3 — mace_select_head"
log_info "Extracting fine-tuned head from $SWA_MODEL → $FINAL_MODEL"

mace_select_head "$SWA_MODEL" \
    --head_name="Default" \
    --output="$FINAL_MODEL" \
    2>&1 | tee -a "$TRAIN_LOG"

head_exit=${PIPESTATUS[0]}

if [[ $head_exit -ne 0 ]]; then
    log_error "SELECT_HEAD" "mace_select_head" \
        "Head extraction failed (exit $head_exit). Falling back to full model: $SWA_MODEL"
    FINAL_MODEL="$SWA_MODEL"
elif [[ ! -s "$FINAL_MODEL" ]]; then
    log_error "SELECT_HEAD" "mace_select_head" \
        "Exit 0 but $FINAL_MODEL is missing or empty. Falling back to: $SWA_MODEL"
    FINAL_MODEL="$SWA_MODEL"
else
    log_info "Head extracted successfully: $FINAL_MODEL"
fi

# =============================================================================
# STEP 4 — Evaluation
# =============================================================================

section "STEP 4 — mace_eval_configs"

if [[ "$SKIP_EVAL" == "true" ]]; then
    log_info "Skipping eval — eval config file was not found at pre-flight."
else
    log_info "Evaluating $FINAL_MODEL on $EVAL_CONFIGS"

    mace_eval_configs \
        --model "$FINAL_MODEL" \
        --configs "$EVAL_CONFIGS" \
        --output "$EVAL_OUTPUT" \
        --default_dtype "$FLOAT_TYPE" \
        --batch_size 2 \
        --device cuda \
        2>&1 | tee -a "$TRAIN_LOG"

    eval_exit=${PIPESTATUS[0]}

    #python analysis/eval_mace_results.py --xyz "$EVAL_OUTPUT" --out_dir results/
    #python analysis/per_frame_error.py --data "$TRAINING_PATH" --model "$FINAL_MODEL" --out results/
    python analysis/analyse_eval_outputs.py --test_xyz "$EVAL_CONFIGS" \
        --model "$FINAL_MODEL" --out_dir results/ --per_element \
    

    if [[ $eval_exit -ne 0 ]]; then
        log_error "EVAL" "mace_eval_configs" \
            "Evaluation failed (exit $eval_exit). Parity plots will be skipped."
        SKIP_PLOTS=true
    elif [[ ! -s "$EVAL_OUTPUT" ]]; then
        log_error "EVAL" "mace_eval_configs" \
            "Eval reported success but $EVAL_OUTPUT is missing or empty."
        SKIP_PLOTS=true
    else
        log_info "Evaluation complete. Results → $EVAL_OUTPUT"
        SKIP_PLOTS=false
    fi
fi

# =============================================================================
# STEP 5 — Parity plots
# =============================================================================

section "STEP 5 — Parity plots"

if [[ "${SKIP_EVAL:-true}" == "true" || "${SKIP_PLOTS:-true}" == "true" ]]; then
    log_info "Skipping parity plots (eval was skipped or failed)."
elif [[ ! -f "$PARITY_SCRIPT" ]]; then
    log_error "PARITY" "plot_parity.py" \
        "Script not found at $PARITY_SCRIPT — skipping plots."
else
    python "$PARITY_SCRIPT" \
        --input "$EVAL_OUTPUT" \
        --prefix "$PLOT_PREFIX" \
        2>&1 | tee -a "$TRAIN_LOG"

    plot_exit=${PIPESTATUS[0]}
    if [[ $plot_exit -ne 0 ]]; then
        log_error "PARITY" "plot_parity.py" \
            "Parity plot script failed (exit $plot_exit). Check $TRAIN_LOG."
    else
        log_info "Parity plots written with prefix: $PLOT_PREFIX"
    fi
fi

# =============================================================================
# STEP 6 — Summary and next-round instructions
# =============================================================================

section "STEP 6 — Round ${ROUND} complete"

log_summary "OK" "Round $ROUND finished. Active model: $FINAL_MODEL"
log_info "===== MACE Training Run Finished: $(date '+%Y%m%d_%H%M') ====="
cp *.log logs/

NEXT_ROUND=$((ROUND + 1))

echo ""
echo "-----------------------------------------------------------------------"
echo "  Round ${ROUND} done. To start Round ${NEXT_ROUND}:"
echo ""
echo "  1. In active_pipeline.py:     set ROUND = ${NEXT_ROUND}"
echo "  2. In mace_geo_opt_base.py:   set ROUND = ${NEXT_ROUND}"
echo "  3. In this script:            set ROUND  = ${NEXT_ROUND}"
echo "                                set FOUNDATION = $FINAL_MODEL"
echo ""
echo "  Then run:"
echo "    python mace_geo_opt_base.py"
echo "    python active_pipeline.py"
echo "    bash   cp2k_sp_round${NEXT_ROUND}/submit_all.sh"
echo "    python active_pipeline.py --parse"
echo "    bash   train_active_learning.sh"
echo "-----------------------------------------------------------------------"
echo ""