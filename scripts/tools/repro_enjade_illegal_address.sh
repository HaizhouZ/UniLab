#!/usr/bin/env bash
# Re-run the December 21 EnJade grasp rollout configurations that failed on CUDA.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/tools/repro_enjade_illegal_address.sh [franka|direct|wuji|parallel] [attempts]

parallel  Original integrated Franka and two-world Wuji runs, launched four seconds apart (default).
franka    Four Franka environments, incremental control (original 700 at iteration 38).
direct    Four Franka environments, direct position control (original 700 at iteration 13).
wuji      Four Wuji environments, current ball model and controller.

Uses the existing UniLab training environment and native EnJade artifacts.
Set UV_PROJECT_ENVIRONMENT or VERTEX_NATIVE_DIR to select different installations.
Logs each attempt under cache/enjade/repro-illegal-address.*. Stops on an error.
EOF
}

case_name=${1:-parallel}
attempts=${2:-1}
case "$case_name" in
    -h|--help) usage; exit 0 ;;
    franka|direct|wuji|parallel) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ ! "$attempts" =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    exit 2
fi

lab_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$lab_dir"
enjade_dir=${ENJADE_DIR:-"$lab_dir/../enjade"}
if [[ -z "${UV_PROJECT_ENVIRONMENT:-}" && -x "$HOME/.cache/unisim-ej/unilab-g1/runner/bin/python" ]]; then
    export UV_PROJECT_ENVIRONMENT="$HOME/.cache/unisim-ej/unilab-g1/runner"
fi
export VERTEX_NATIVE_DIR=${VERTEX_NATIVE_DIR:-"$enjade_dir/build/native"}
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

mkdir -p cache/enjade
log_dir=$(mktemp -d "$lab_dir/cache/enjade/repro-illegal-address.XXXXXX")
printf 'Logs: %s\n' "$log_dir"
uv run --no-sync python - <<'PY' | tee "$log_dir/environment.txt"
import sys
import torch
import enjade
import unilab
import unisim
from unisim.backend.enjade import backend

print("Python:", sys.executable)
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("UniLab:", unilab.__file__)
print("UniSim:", unisim.__file__)
print("EnJade:", enjade.__file__)
print("Adapter:", backend.__file__)
print("GPU:", torch.cuda.get_device_name(0))
PY

if [[ "$case_name" != wuji && ! -f cache/enjade/franka.npz ]]; then
    uv run --no-sync python scripts/tools/prepare_enjade_grasps.py --enjade "$enjade_dir" --task franka
fi
if [[ "$case_name" == wuji || "$case_name" == parallel ]]; then
    if [[ ! -f cache/enjade/wuji.npz ]]; then
        uv run --no-sync python scripts/tools/prepare_enjade_grasps.py --enjade "$enjade_dir" --task wuji
    fi
fi

# The original parallel run used the automatically sized Wuji contact buffer.
# Leave the current cached training asset untouched and copy only the model.
if [[ "$case_name" == parallel ]]; then
    export REPRO_WUJI_MODEL="$log_dir/wuji-original-capacity.npz"
    uv run --no-sync python - <<'PY'
import os
import enjade

model = enjade.Model.load("cache/enjade/wuji.npz")
model.contact.capacity = 0
model.save(os.environ["REPRO_WUJI_MODEL"])
PY
fi

common=(algo.max_iterations=100 algo.save_interval=25 algo.seed=1)
franka=(--task franka_grasp_cloth algo.num_envs=4 env.actions.joints.max_increment=0.04)
direct=(--task franka_grasp_cloth algo.num_envs=4
    'env.actions.joints._target_=unilab.envs.mdp.JointPositionActionCfg'
    '~env.actions.joints.max_increment' '~env.actions.joints.scale'
    '+env.actions.joints.scale={panda_joint.*:0.12,panda_finger_joint.*:0.025}')
wuji=(--task wuji_grasp_ball algo.num_envs=4)

run_train() {
    local logfile=$1
    shift
    local args=(uv run --no-sync train --algo ppo --sim enjade "${common[@]}" "$@")
    printf '%q ' "${args[@]}" > "$logfile"
    printf '\n' >> "$logfile"
    "${args[@]}" 2>&1 | tee -a "$logfile"
}

for ((attempt=1; attempt<=attempts; attempt++)); do
    printf 'Attempt %d/%d (%s)\n' "$attempt" "$attempts" "$case_name"
    status=0
    if [[ "$case_name" == parallel ]]; then
        run_train "$log_dir/wuji-$attempt.log" --task wuji_grasp_ball algo.num_envs=2 \
            env.actions.joints.max_increment=0.04 "env.scene.model_file=$REPRO_WUJI_MODEL" &
        wuji_pid=$!
        sleep 4
        run_train "$log_dir/franka-$attempt.log" "${franka[@]}" || status=$?
        wait "$wuji_pid" || status=$?
    elif [[ "$case_name" == direct ]]; then
        run_train "$log_dir/direct-$attempt.log" "${direct[@]}" || status=$?
    elif [[ "$case_name" == wuji ]]; then
        run_train "$log_dir/wuji-$attempt.log" "${wuji[@]}" || status=$?
    else
        run_train "$log_dir/franka-$attempt.log" "${franka[@]}" || status=$?
    fi

    if grep -q 'cudaErrorIllegalAddress\|illegal memory access' "$log_dir"/*-"$attempt".log; then
        printf 'CUDA illegal address reproduced. See %s\n' "$log_dir" >&2
        exit 1
    fi
    if ((status != 0)); then
        printf 'Training failed with exit code %d. See %s\n' "$status" "$log_dir" >&2
        exit "$status"
    fi
done

printf 'No CUDA illegal address observed in %d attempt(s). Logs: %s\n' "$attempts" "$log_dir"
