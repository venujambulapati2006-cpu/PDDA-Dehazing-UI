#!/usr/bin/env bash
set -e

# Activate virtual environment
source "$(dirname "$0")/.venv/bin/activate"

# Run evaluation script
python3 Eval.py "$@"
