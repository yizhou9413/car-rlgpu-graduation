#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
algorithm="${ALGORITHM:-ppo}"
case "$algorithm" in
    ppo|sac|td3|rarl) runner="$script_dir/../../training/runners/run_$algorithm.py" ;;
    *) printf 'Unknown algorithm %s\n' "$algorithm" >&2; exit 2 ;;
esac

if [ "$algorithm" != rarl ]; then
    set -- --disturbed --randomize-tyre small "$@"
fi
training=$(python "$runner" train fixed_circle_iwd \
    --mlp-size-last 16 --horizon 20 --epochs 500 --quiet "$@")
printf '%s\n' "$training"
run_dir=$(printf '%s\n' "$training" | sed -n 's/^Run directory: //p')
evaluation=$(python "$runner" test fixed_circle_iwd --run-dir "$run_dir" --quiet)
printf '%s\n' "$evaluation"
eval_dir=$(printf '%s\n' "$evaluation" | sed -n 's/^Run directory: //p')
python "$script_dir/plot.py" --run-dir "$eval_dir"
