#!/usr/bin/env bash
# One-time setup on a Linux GPU node. From the repo root: source scripts/env.sh && bash scripts/setup.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${REPOS:?source scripts/env.sh first}"
mkdir -p "$UNIVERSAL_BRAIN_DIR" "$NEURALSET_STUDY_FOLDER" "$NEURALSET_PRESETS_CACHE_FOLDER" "$HF_HOME" "$REPOS"
if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
  apt-get update -qq && apt-get install -y -qq git git-annex rsync awscli tmux >/dev/null || true
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
# pinned sources (the versions this repo was tested with)
clone() { [ -d "$REPOS/$1" ] || git clone -q "https://github.com/facebookresearch/$1.git" "$REPOS/$1"; git -C "$REPOS/$1" checkout -q "$2"; }
clone neuroai 830d162
clone universal-brain 8bb91c7
cd "$ROOT"
uv venv -q --allow-existing -p 3.12 .venv
R=$REPOS/neuroai
VIRTUAL_ENV=$ROOT/.venv uv pip install -q \
  -e "$R/neuralset-repo[all]" -e "$R/neuralfetch-repo[all,quickstart]" \
  -e "$R/neuraltrain-repo[pretrain]" -e "$R/neuralbench-repo" \
  -e "$REPOS/universal-brain" -e "$ROOT"
.venv/bin/python -c "import torch; print('torch', torch.__version__, torch.cuda.device_count(), 'GPUs')"
.venv/bin/python -c "import neuralset as ns; print(len(ns.Study.catalog()), 'study classes')"
.venv/bin/hf auth whoami || echo "run: .venv/bin/hf auth login  (token with access to meta-llama/Llama-3.2-3B)"
