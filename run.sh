#!/bin/bash
set -e

# Script to run CUDA NPP Cartoon Image Processing application
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/bin/cartoonNPP"

if [ ! -f "$BIN" ]; then
    echo "Executable $BIN not found. Building first with make..."
    make -C "$SCRIPT_DIR"
fi

mkdir -p "$SCRIPT_DIR/data/output"

if [ $# -eq 0 ]; then
    echo "Running cartoon processing on default Lena.png..."
    "$BIN" --input "$SCRIPT_DIR/data/Lena.png" --output "$SCRIPT_DIR/data/output" --benchmark
else
    "$BIN" "$@"
fi
