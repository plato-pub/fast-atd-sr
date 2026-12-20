#!/usr/bin/env bash
# Enlarge images with ATD, using the optimised model in src/fast and the project's Python environment (.venv in this
# folder), which Poetry creates the first time this script runs.
#
# Examples:
#   ./upscale.sh samples/k23_clean_input.png
#       Enlarges the parrot four times and saves it as out/k23_clean_x4.png.
#   ./upscale.sh --scale 2 -o samples samples/knitter_input.png
#       Enlarges the painting two times and saves it as samples/knitter_x2.png.
#   ./upscale.sh --help
#       Lists all the options of infer.py.

# Stop at the first command that fails, at any use of an unset variable, and at a failure anywhere in a pipeline.
set -euo pipefail
# The repository's top folder, which is the folder this script is in, as a full path.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The folder with infer.py and the optimised model.
src="$root/src/fast"
# The default checkpoint file. It is 81 MB and is not stored in git.
weights="$root/weights/4xNomosWebPhoto_atd.safetensors"

# On the first run there is no Python environment yet, so create it.
if [ ! -x "$root/.venv/bin/python" ]; then
    # Poetry creates the Python environment and installs its packages, so it must be installed for this step.
    command -v poetry >/dev/null || { echo "Poetry is required to create .venv (e.g. brew install poetry)" >&2; exit 1; }
    # Say what is happening. Messages go to the error stream, so they do not mix with the program's output.
    echo "Creating the venv in .venv ..." >&2
    # Install the exact package versions recorded in poetry.lock: torch, safetensors, numpy and pillow; with an NVIDIA
    # card, also ninja, which builds the CUDA kernels on their first use (that also needs CUDA's nvcc).
    extras=""
    if command -v nvidia-smi >/dev/null; then extras="--extras cuda"; fi
    # $extras is left unquoted on purpose, so that it splits into its two words, or into none when it is empty.
    (cd "$root" && poetry install --no-interaction $extras)
fi
# The model cannot run without the checkpoint, unless a different one is given with --weights.
if [ ! -f "$weights" ] && [[ " $* " != *" --weights"* ]]; then
    # Say where the checkpoint belongs.
    echo "Missing checkpoint: put 4xNomosWebPhoto_atd.safetensors in $root/weights/" >&2
    # Report failure to whatever called this script.
    exit 1
fi
# Run infer.py with all the options given to this script. It runs from the current folder, so relative paths in the
# options still point to the right files. "exec" replaces this script with Python, so no extra process is left over.
exec "$root/.venv/bin/python" "$src/infer.py" "$@"
