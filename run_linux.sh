#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python_bin="${VOLLEYLITICS_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if [[ -x "$HOME/.venv-rocm/bin/python" ]]; then
        python_bin="$HOME/.venv-rocm/bin/python"
    else
        python_bin="$SCRIPT_DIR/.venv-linux/bin/python"
        if [[ ! -x "$python_bin" ]]; then
            echo "Linux environment not found. Running automatic setup..."
            bash "$SCRIPT_DIR/setup_linux.sh" --backend auto
        fi
    fi
fi

# Use an app-local HIP runtime when installed, e.g. on affected CachyOS builds.
rocm_lib_dir="${XDG_DATA_HOME:-$HOME/.local/share}/volleylitics/rocm/lib"
if [[ -f "$rocm_lib_dir/libamdhip64.so.7" ]]; then
    export LD_LIBRARY_PATH="$rocm_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/opt/rocm/lib"
fi

case "${1:-}" in
    ""|--check)
        if ! "$python_bin" -c 'import tkinter'; then
            echo "Volleylitics requires Tk support for $python_bin." >&2
            exit 1
        fi
        exec "$python_bin" "$SCRIPT_DIR/volleylitics_gui.py" "$@"
        ;;
    *)
        exec "$python_bin" "$SCRIPT_DIR/run_pipeline.py" "$@"
        ;;
esac
