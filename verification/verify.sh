#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
if [[ -x .venv/bin/python ]]; then
  python_bin="${PYTHON:-.venv/bin/python}"
else
  python_bin="${PYTHON:-python3}"
fi
export RETICULATE_PYTHON
RETICULATE_PYTHON="$("$python_bin" -c 'import sys; print(sys.executable)')"
mkdir -p .lake/build

for option in "$@"; do
  case "$option" in
    --package|--write) ;;
    *) echo "Usage: ./verify.sh [--package] [--write]" >&2; exit 2 ;;
  esac
done

# Default mode compares live evidence with the tracked files.
Rscript --vanilla jax_bridge/run.R "$@"
if [[ " $* " == *" --package "* ]]; then
  Rscript --vanilla test-package.R
fi
lake build FastRR
export LEAN_PATH
LEAN_PATH="$(lake env printenv LEAN_PATH)"
if ! cmp -s FastRR/Observations.lean .lake/build/Live.lean; then
  echo "Checking different live CPU words against the same reference expressions."
  lean -DautoImplicit=false -DwarningAsError=true .lake/build/Live.lean
fi
for source in FastRR/*.lean; do
  module="${source%.lean}"
  grep -qxF "import all ${module//\//.}" Audit.lean || {
    echo "Missing audit import for $source" >&2
    exit 1
  }
done
lean -DautoImplicit=false -DwarningAsError=true Audit.lean
LEAN_NUM_THREADS=2 leanchecker -v FastRR
echo "Lean kernel replay and JAX checks passed."
