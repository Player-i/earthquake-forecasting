#!/usr/bin/env bash
# Run from any directory with the project environment active. Do not write to tracked files.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset QUAKE_ROOT
mode=${1:-replay}
case "$mode" in
  replay)
    python -m challenge_replication.replay
    python -m challenge_ensemble.replay
    python -m challenge_transfer.verify
    python -m challenge_rolling.report
    python -m challenge_nkf.report --check
    python -m challenge_autostpp.report --check
    python -m challenge_ml.report --check
    python -m challenge_recent.report --check
    python -m challenge_issue.report
    python -m challenge_replication.scoreboard
    exit 0 ;;
  nz|california|challengers|weeks|neural) ;;
  *) echo 'Modes: replay, nz, california, challengers, weeks, neural' >&2; exit 2 ;;
esac
out=$(mktemp -d)
echo "Output directory $out"
if [[ $mode == nz ]]; then
  python -m challenge_transfer.run --output "$out/nz"
  python -m challenge_transfer.verify "$out/nz"
  exit 0
fi
export QUAKE_WORKDIR="${QUAKE_WORKDIR:-$out/inputs}"
archive="${QUAKE_ANNUAL:-$out/annual}"
bench="$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo"
if [[ ! -d $bench ]]; then
  mkdir -p "$(dirname "$bench")"
  git clone --no-checkout https://github.com/ss15859/EarthquakeNPP.git "$bench"
  git -C "$bench" checkout --detach 26d18048e1ca8ff2b02c7016b993de48ed0760f5
fi
# Each driver verifies the 33 EarthquakeNPP inputs and annual SCEDC hashes.
case "$mode" in
  california)
    python -m challenge_replication.refit --archive "$archive" --output "$out/refit"
    python -m challenge_replication.replay --folder "$out/refit" --write ;;
  challengers)
    for arm in rolling ml recent; do
      python -m "challenge_$arm.run" --archive "$archive" --output "$out/$arm"
    done
    python -m challenge_rolling.report --folder "$out/rolling"
    python -m challenge_ml.report "$out/ml" --check
    python -m challenge_recent.report "$out/recent" --check ;;
  weeks)
    python -m challenge_issue.run --archive "$archive" --output "$out/issue"
    python -m challenge_issue.report --folder "$out/issue" --write
    python -m challenge_issue.report --folder "$out/issue" ;;
  neural)
    python -m challenge_nkf.prepare "$QUAKE_WORKDIR" "$archive" "$out/m3.npz"
    python -m challenge_nkf.replay "$out/m3.npz" ;;
esac
