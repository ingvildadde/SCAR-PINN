#!/bin/bash
# Data-sparsity sweep: data-only network vs PINN at g_il = 0.01 (case_1).
#
# For every seed and every number of supervised vertices, trains
#   - a data-only network (physics weights 0) and
#   - a PINN (data + IC + physics, scar-oversampled collocation),
# with the same number of updates, then evaluates both on the full field.
#
# Finished runs (with model_final.pth) are skipped, so the script can be
# restarted after a crash. Run from the repository root:
#   nohup setsid bash scripts/sweep_data_sparsity.sh > experiments/sweep_sparsity/sweep.log 2>&1 &

set -u
CASE=case_1
UPDATES=${UPDATES:-20000}
ROOT=${ROOT:-experiments/sweep_sparsity}
CSV=$ROOT/results.csv
PYTHON=${PYTHON:-python3}
# Extra train_pinn.py arguments for both models (e.g. --vm-only) and a suffix for their tags.
read -r -a EXTRA_ARGS <<< "${EXTRA_ARGS:-}"
TAG_SUFFIX=${TAG_SUFFIX:-}
# Extra evaluate_runs.py arguments (e.g. "--sims all" for multi-g_il runs).
read -r -a EVAL_ARGS <<< "${EVAL_ARGS:-}"
# Models to train: "dataonly pinn" (default), or only one of them.
read -r -a MODELS <<< "${MODELS:-dataonly pinn}"

# Vertex strides: 72344 vertices -> about 25, 50, 100 and 200 supervised vertices.
read -r -a STRIDES <<< "${STRIDES:-2894 1447 724 362}"
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"

mkdir -p "$ROOT/logs"

run_one() {  # tag, extra arguments...
    local tag=$1; shift
    local existing
    existing=$(ls -d "$ROOT/$CASE"/run_"${tag}"_* 2>/dev/null | head -n 1)
    if [ -n "$existing" ] && [ -f "$existing/model_final.pth" ]; then
        echo "$(date '+%F %T') skip $tag (done: $existing)"
        return
    fi
    [ -n "$existing" ] && rm -rf "$ROOT/$CASE"/run_"${tag}"_*   # remove an unfinished attempt
    echo "$(date '+%F %T') start $tag"
    if $PYTHON train_pinn.py --case "$CASE" --tag "$tag" --updates "$UPDATES" \
            --output-root "$ROOT" "${EXTRA_ARGS[@]}" "$@" > "$ROOT/logs/$tag.log" 2>&1; then
        local run_dir
        run_dir=$(ls -d "$ROOT/$CASE"/run_"${tag}"_* | head -n 1)
        $PYTHON scripts/evaluate_runs.py "$run_dir" --csv "$CSV" "${EVAL_ARGS[@]}"
    else
        echo "$(date '+%F %T') FAILED $tag (see $ROOT/logs/$tag.log)"
    fi
}

for seed in "${SEEDS[@]}"; do
    for stride in "${STRIDES[@]}"; do
        for model in "${MODELS[@]}"; do
            if [ "$model" = dataonly ]; then
                run_one "stride${stride}_seed${seed}${TAG_SUFFIX}_dataonly" --seed "$seed" --data-stride "$stride" --no-physics
            else
                run_one "stride${stride}_seed${seed}${TAG_SUFFIX}_pinn" --seed "$seed" --data-stride "$stride"
            fi
        done
    done
done
echo "$(date '+%F %T') sweep finished; results in $CSV"
