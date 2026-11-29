#!/usr/bin/zsh
# Run a repo Python command on the CLAIX-2025 GPU login node login25-g-1 (AMD EPYC; thes2192 may not submit to c25g,
# but the login node's GPUs are usable, killed after 30 min). The .venv's python is the Intel (sapphirerapids) build and
# segfaults there on `import torch`; the node's own (zen4) build of the same Python 3.12.3 runs the venv's packages.
# Usage (on login25-g-1, any directory): scripts/jobscripts/login25g_run.sh <gpu index> <script.py> [args...]
set -euo pipefail
REPO=/rwthfs/rz/cluster/home/yh522379/realchords-pytorch
cd "$REPO"
module load Python/3.12.3 >/dev/null 2>&1
module load FFmpeg/7.0.2 >/dev/null 2>&1
export PYTHONPATH="$REPO:$REPO/.venv/lib/python3.12/site-packages"
export PATH="$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/lib:$HOME/.local/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR=/hpcwork/thes2192/realchords/.cache/torch_extensions_zen4
mkdir -p "$TORCH_EXTENSIONS_DIR"
export CUDA_VISIBLE_DEVICES="$1"
shift
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES python $(command -v python3) start $(date -Is)"
python3 "$@"
echo "end $(date -Is)"
