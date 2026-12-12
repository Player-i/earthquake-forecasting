#!/bin/sh
# Build libetasfast.so: pair loops with -ffast-math (vectorized exp/log), the rest with strict IEEE math.
# VECW: preferred vector width in bits for the pair loops (default 512 where the CPU has AVX-512, else 256).
# OUT: output path (default etasfast/libetasfast.so).
set -e
cd "$(dirname "$0")"
OUT=${OUT:-etasfast/libetasfast.so}
if [ -z "$VECW" ]; then
    if grep -q avx512f /proc/cpuinfo 2>/dev/null; then VECW=512; else VECW=256; fi
fi
TMP=$(mktemp -d)
gcc -O3 -march=native -mprefer-vector-width="$VECW" -fopenmp -fPIC -ffast-math -c csrc/hot.c -o "$TMP/hot.o"
gcc -O3 -march=native -fopenmp -fPIC -Wall -Wno-unused-variable -Wno-misleading-indentation -c csrc/etasfast.c -o "$TMP/etasfast.o"
gcc -shared -fopenmp -o "$OUT" "$TMP/hot.o" "$TMP/etasfast.o" -lmvec -lm
rm -rf "$TMP"
