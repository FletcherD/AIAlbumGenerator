#!/bin/bash
# Generate one album and tweet it, keeping a log of the run. Extra arguments go to albumgen.generate.
set -o pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
uv run python -m albumgen.generate "$@" 2>&1 | tee "logs/generation_$(date +%s).txt"
