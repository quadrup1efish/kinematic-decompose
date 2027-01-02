#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash sync.sh [--test]'
    echo 'Sync .venv from uv.lock, check the native backend, and optionally run smoke tests.'
}

if (( $# > 1 )); then usage >&2; exit 2; fi
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --test|'') ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
die() { echo "Error: $*" >&2; exit 1; }

echo '[1/4] Checking build tools'
for tool in "${CC:-cc}" "${CXX:-c++}" make; do
    command -v "${tool%% *}" >/dev/null || die "Missing build tool: $tool"
done

echo '[2/4] Checking uv'
uv_bin=$(command -v uv || true)
if [[ -z $uv_bin ]]; then
    uv_bin="$HOME/.local/bin/uv"
    if [[ ! -x $uv_bin ]]; then
        echo 'Installing uv 0.11.3 in ~/.local/bin (no sudo or shell profile changes)'
        url=https://astral.sh/uv/0.11.3/install.sh
        installer=$(mktemp)
        trap 'rm -f "$installer"' EXIT
        if command -v curl >/dev/null; then
            curl -fsSL --retry 2 "$url" -o "$installer"
        elif command -v wget >/dev/null; then
            wget -O "$installer" "$url"
        else
            die 'Install curl, wget or uv first.'
        fi
        UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh "$installer"
    fi
fi
"$uv_bin" --version

echo '[3/4] Syncing dependencies and building the native backend (first build requires network access)'
if [[ -e .venv && ! -x .venv/bin/python ]]; then
    die 'Existing .venv is not a usable Python environment; move it aside first.'
fi
if [[ -x .venv/bin/python ]]; then
    python_bin="$PWD/.venv/bin/python"
else
    python_bin=$("$uv_bin" python find --system '>=3.11,<3.15' 2>/dev/null || cat .python-version)
fi
echo "Python: $python_bin"
"$uv_bin" sync --locked --inexact --python "$python_bin"

echo '[4/4] Checking imports'
.venv/bin/python -c 'import sys, kinematic_decompose as kd
from kinematic_decompose.potential import Potential
from kinematic_decompose.pipeline import kinematic_decomposition_pipeline
print("Python", sys.version.split()[0], "|", kd.__file__)
print("Native potential backend: OK")'

if [[ ${1:-} == --test ]]; then
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
    .venv/bin/python -m pytest -q --tb=short tests/test_potential_density.py \
        tests/test_calculation_guardrails.py tests/test_inner_cgm.py
fi
printf 'Ready. Activate with: source %q\n' "$PWD/.venv/bin/activate"
