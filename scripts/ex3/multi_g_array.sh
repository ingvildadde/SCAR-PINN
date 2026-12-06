#!/bin/bash
# Multi-g_il experiment on eX3: 2 splits x 3 models x 3 seeds = 18 array tasks.
#
#   splits: paper (interpolation + extrapolation to large g_il)
#           block (block cases g_il < 0.02 held out of the data)
#   models: dataonly     physics weights 0
#           pinn_strict  physics only at the training g_il
#           pinn_range   physics at g_il drawn log-uniformly from 0.005-0.12
#   common: case_1, 200 supervised vertices (stride 362), Vm only, log(g_il) input,
#           UPDATES Adam updates (default 60000)
#
# Each task trains one run, then evaluates it on all 19 simulations into
# $ROOT/results/<tag>.csv. Finished runs are not retrained, so a failed task can be
# resubmitted on its own (e.g. sbatch --array=7 ...). Summarise with
#   pipenv run python scripts/summarize_multi_g.py $ROOT
#
# Submit from the repository root (the data must be in data/scar_ep_case_1.h5):
#   mkdir -p slurm_output && sbatch scripts/ex3/multi_g_array.sh
#SBATCH --job-name=scar-multi-g
#SBATCH --partition=hgx2q,a100q,h200q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00-04:00:00
#SBATCH --array=0-17
#SBATCH --output=slurm_output/multig_%A_%a.out
#SBATCH --error=slurm_output/multig_%A_%a.err

set -u
ulimit -v unlimited

SPLITS=(${SPLITS:-paper block})
MODELS=(${MODELS:-dataonly pinn_strict pinn_range})
SEEDS=(${SEEDS:-1 2 3})
UPDATES=${UPDATES:-60000}
STRIDE=${STRIDE:-362}
ROOT=${ROOT:-experiments/multi_g}
CASE=case_1

i=${SLURM_ARRAY_TASK_ID:?run as a SLURM array task or set SLURM_ARRAY_TASK_ID}
n_seeds=${#SEEDS[@]}; n_models=${#MODELS[@]}
n_tasks=$(( ${#SPLITS[@]} * n_models * n_seeds ))
if [ "$i" -ge "$n_tasks" ]; then
    echo "Task $i out of range (only $n_tasks combinations)"; exit 1
fi
split=${SPLITS[$(( i / (n_models * n_seeds) ))]}
model=${MODELS[$(( (i / n_seeds) % n_models ))]}
seed=${SEEDS[$(( i % n_seeds ))]}
tag="${split}_${model}_seed${seed}"

case $model in
    dataonly)    model_args=(--no-physics --collocation-g train) ;;
    pinn_strict) model_args=(--collocation-g train) ;;
    pinn_range)  model_args=(--collocation-g range --g-range 0.005 0.12) ;;
    *) echo "Unknown model $model"; exit 1 ;;
esac

# Python: pipenv on eX3 (one sync at a time across the array), or $PYTHON if set.
if [ -n "${PYTHON:-}" ]; then
    PY=($PYTHON)
else
    module purge
    export WORKON_HOME="$HOME/.virtualenvs/$(uname -m)"
    mkdir -p "$WORKON_HOME"
    flock "$WORKON_HOME/.pipenv_sync.lock" pipenv sync
    PY=(pipenv run python)
fi

echo "Task $i: split=$split model=$model seed=$seed updates=$UPDATES host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
mkdir -p "$ROOT/results" "$ROOT/logs"

run_dir=$(ls -d "$ROOT/$CASE"/run_"${tag}"_* 2>/dev/null | head -n 1)
if [ -n "$run_dir" ] && [ -f "$run_dir/model_final.pth" ]; then
    echo "Already trained: $run_dir"
else
    [ -n "$run_dir" ] && rm -rf "$ROOT/$CASE"/run_"${tag}"_*   # unfinished attempt
    "${PY[@]}" train_pinn.py --case "$CASE" --tag "$tag" --seed "$seed" --data-stride "$STRIDE" \
        --updates "$UPDATES" --output-root "$ROOT" --vm-only --split "$split" --g-input log \
        "${model_args[@]}" > "$ROOT/logs/$tag.log" 2>&1 \
        || { echo "Training failed; see $ROOT/logs/$tag.log"; tail -20 "$ROOT/logs/$tag.log"; exit 1; }
    grep "^\[Phase" "$ROOT/logs/$tag.log"
    run_dir=$(ls -d "$ROOT/$CASE"/run_"${tag}"_* | head -n 1)
fi

csv="$ROOT/results/$tag.csv"
rm -f "$csv"
"${PY[@]}" scripts/evaluate_runs.py "$run_dir" --sims all --csv "$csv" \
    || { echo "Evaluation failed"; exit 1; }
echo "Task $i done at $(date); results in $csv"
