#!/usr/bin/env bash
set -uo pipefail

SIZES=(small medium large xl 10B)

for size in "${SIZES[@]}"; do
    echo "=========================================="
    echo "Running benchmark: --model_size=${size} $*"
    echo "=========================================="
    if ! uv run python cs336_systems/benchmark.py --model_size="$size" "$@"; then
        echo "WARNING: --model_size=${size} failed (exit $?), continuing..." >&2
    fi
done