#!/usr/bin/env bash
# From the repository root, use separate development and evaluation passes.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export WORKERS="${WORKERS:-3}"
export QUAKE_ROOT="$PWD"
export QUAKE_WORKDIR="${QUAKE_WORKDIR:-$HOME/quake-work}"
case "${1:-}" in
  develop)
    python -m seven.partition development
    python -m pytest -q seven
    python -m seven.fit
    python -m seven.train
    python -m seven.score val
    python -m seven.audit dev
    python -m seven.seal
    ;;
  evaluate)
    python -c "from seven.seal import validate,verify; verify(); validate()"
    python -m seven.partition held
    OMP_NUM_THREADS=2 python -m seven.score test
    python -m seven.audit evaluation
    ;;
  *) echo 'Use develop or evaluate' >&2; exit 2;;
esac
