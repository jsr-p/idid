#!/usr/bin/env bash

# Processes results of all simulation experiments of paper

set -euo pipefail

mkdir -p data output figs results

# These must match the non-smoke run in scripts/all_sim.sh.
n=10000
b=1499
n_exp1=5000
b_exp1=4999
n_exp2_g=20_000

echo "[all_proc] experiment 1: processing effbounds results"
python scripts/sim_exps.py proc-exp1 --n "$n_exp1" --reps "$b_exp1"

echo "[all_proc] experiment 2: processing staggered exposure results"
python scripts/sim_exps.py proc-exp2 --n "$n" --b "$b"
python scripts/sim_exps.py proc-exp2-agg --n "$n" --b "$b"
python scripts/sim_exps.py proc-exp2-group --n "$n_exp2_g" --b "$b"
python scripts/sim_exps.py proc-exp2-tests --n "$n" --n-group "$n_exp2_g" --b "$b"

echo "[all_proc] experiment 3: processing one-sided compliance results"
python scripts/sim_exps.py proc-sim-onesided-mper --n "$n" --b "$b"
