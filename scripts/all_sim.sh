#!/usr/bin/env bash

# Conducts all simulation experiments of paper

set -euo pipefail

mkdir -p data output figs results

smoke_test=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            smoke_test=true
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

if [[ "$smoke_test" == true ]]; then
    n=10_000
    b=1        
    b_exp1=1  
    n_exp1=5_000
    # full run: 20_000 (double sample because groups are split by F)
    n_exp2_g=20_000
else
    n=10_000
    b=1499
    b_exp1=4999
    n_exp1=5_000
    n_exp2_g=20_000
fi


exp2_base(){
	for control in never notyet; do
		echo "Running with control=$control -- panel"
		python scripts/sim_exps.py sim2 --n $n --b $b --balanced --control "$control" --confounded --t 5
		echo "Running with control=$control -- rcs"
		python scripts/sim_exps.py sim2 --n $n --b $b --no-balanced --control "$control" --confounded --t 5
	done
}

exp2_group(){
	for control in never notyet; do
		echo "Running with control=$control -- panel"
		python scripts/sim_exps.py sim2-diff --n "$n_exp2_g" --b $b --balanced --control "$control" --confounded --t 5
		echo "Running with control=$control -- rcs"
		python scripts/sim_exps.py sim2-diff --n "$n_exp2_g" --b $b --no-balanced --control "$control" --confounded --t 5
	done
}

## Experiment 1
echo "[all_sim] experiment 1: effbounds + proc-exp1 jobs"
python scripts/sim_exps.py exp1-effbounds
python scripts/sim_exps.py exp1 --n "$n_exp1" --reps "$b_exp1" --seed 42

## Experiment 2
echo "[all_sim] experiment 2: staggered exposure jobs"
echo "[all_sim] experiment 2: exp2"
exp2_base
echo "[all_sim] experiment 2: group"
exp2_group

## Experiment 3
echo "[all_sim] experiment 3: one-sided compliance jobs"
python scripts/sim_exps.py sim-onesided-mper --n $n --b $b --balanced
python scripts/sim_exps.py sim-onesided-mper --n $n --b $b --no-balanced
