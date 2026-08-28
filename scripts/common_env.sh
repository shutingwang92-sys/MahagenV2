#!/usr/bin/env bash
# Shared, portable paths for the TR-Molgen reproduction scripts.
# Override any variable before submitting a job when files live elsewhere.

if [[ -z "${REPO_ROOT:-}" ]]; then
  echo "[paths][error] REPO_ROOT is not set." >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ! -d "$REPO_ROOT/core" ]]; then
  echo "[paths][error] '$REPO_ROOT' is not the repository root (core/ is missing)." >&2
  echo "[paths][hint] cd to the cloned repository or export REPO_ROOT=/path/to/TR-Molgen." >&2
  return 2 2>/dev/null || exit 2
fi

export CORE_ROOT="${CORE_ROOT:-$REPO_ROOT/core}"
export FULL_ASSET_ROOT="${FULL_ASSET_ROOT:-$REPO_ROOT/assets/full_model}"
export SHARED_PREDICTOR_ROOT="${SHARED_PREDICTOR_ROOT:-$REPO_ROOT/assets/shared_predictor}"
export DATA_ROOT="${DATA_ROOT:-$CORE_ROOT/data}"
export DFT_ROOT="${DFT_ROOT:-$REPO_ROOT/work/dft_validation}"
export REINVENT4_SRC="${REINVENT4_SRC:-$REPO_ROOT/external/REINVENT4}"
export GRAPHDIT_SRC="${GRAPHDIT_SRC:-$REPO_ROOT/external/Graph-DiT}"

activate_conda() {
  local env_name="$1"
  local conda_cmd=""
  if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
    conda_cmd="$CONDA_EXE"
  elif command -v conda >/dev/null 2>&1; then
    conda_cmd="$(command -v conda)"
  elif [[ -n "${CONDA_ROOT:-}" && -x "${CONDA_ROOT}/bin/conda" ]]; then
    conda_cmd="${CONDA_ROOT}/bin/conda"
  else
    echo "[env][error] conda was not found." >&2
    echo "[env][hint] Put conda on PATH or export CONDA_ROOT=/path/to/miniconda3." >&2
    return 127
  fi
  eval "$("$conda_cmd" shell.bash hook)"
  conda activate "$env_name"
}
