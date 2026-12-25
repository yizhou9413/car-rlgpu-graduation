#!/bin/sh
set -eu
cd "$(dirname "$0")"
algorithm="${ALGORITHM:-ppo}"

python ../../run.py train fixed_circle_iwd --vehicle-model 14dof --algorithm "$algorithm" --car-preset xcar \
    --mlp-size-last 16 --horizon 20 --epochs 500 \
    --disturbed --randomize-tyre small --exp-name default --quiet
python ../../run.py test fixed_circle_iwd --vehicle-model 14dof --algorithm "$algorithm" --car-preset xcar \
    --exp-name default --quiet
python plot.py --filename circle_exp
