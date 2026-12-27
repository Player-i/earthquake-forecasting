#!/usr/bin/env bash
# Run at the repository root, with dependencies installed. Use a fresh copy
# to keep the saved results separate from a new numerical run.
set -euo pipefail
cd "$(dirname "$0")/.."
export QUAKE_ROOT="$PWD"
export QUAKE_WORKDIR="${QUAKE_WORKDIR:-$HOME/quake-work}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$QUAKE_WORKDIR/stockman" results/stockman/fits
export TMPDIR="$QUAKE_WORKDIR/stockman"
OMP_NUM_THREADS=2 python -m stockman.fit
export OMP_NUM_THREADS=3
python -m stockman.panel prepare train val refit official later continuation
python -m stockman.panel prepare official later continuation --space
python -m stockman.panel augment train val refit official later continuation
python -m stockman.panel augment official later continuation --space
export OMP_NUM_THREADS=1
python -m stockman.calibrate
python -m stockman.initial
python -m stockman.climb
python -m stockman.assess
python -m stockman.summary
python -m stockman.audit
python -m stockman.diagnostics
python -m pytest -q stockman
python -m stockman.figure
