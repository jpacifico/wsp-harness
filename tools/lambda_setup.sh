#!/usr/bin/env bash
# Sets up a Lambda instance (a virtual machine: Ubuntu, one GPU with 80 GB, a user with sudo) the way the Colab
# launcher sets up a Colab server, so that the same configurations run unchanged. A virtual machine lets the Codex
# sandbox work, so agent sessions can run there (unlike a RunPod pod: see tools/runpod_setup.sh and docs/guide.md).
# The same steps should fit any Ubuntu virtual machine with an NVIDIA GPU; only Lambda was tried.
#
#   1. /content, owned by you (the configurations use /content/... paths), and the backup folder
#      /content/drive/MyDrive/wsp_backups: there is no Google Drive here, the backups stay on the instance's disk
#   2. Node 20, bubblewrap and the Codex CLI (the agent; not needed for runs with no agent session)
#   3. unprivileged user namespaces allowed: Ubuntu 24.04 restricts them, and the Codex sandbox needs them
#   4. a Python 3.12 environment in /content/venv
#   5. the code in /content/chocolatine-wsp (the configurations name that folder among the agent's forbidden paths)
#   6. the dependencies (install.sh): vLLM, lm_eval, math-verify…
#
# On the instance:   bash lambda_setup.sh [BRANCH]        (BRANCH: main by default)
# Safe to run again. It asks for no key and stores none.
# Then, for an agent session:  codex login --device-auth
#
# Everything on a Lambda instance is lost when it is terminated, unless it is on a persistent filesystem attached at
# launch: copy the backups (and whatever else you keep) to another machine first.
set -euo pipefail
BRANCH="${1:-main}"
CODE_REPO="${CODE_REPO:-https://github.com/jpacifico/wsp-harness.git}"
CODE_DIR=/content/chocolatine-wsp
CODEX_VERSION="${CODEX_VERSION:-0.177.1}"        # the version of the sessions that ran on Lambda (2026-12-12)

echo "== 1. /content and the backup folder"
sudo mkdir -p /content && sudo chown "$USER" /content
mkdir -p /content/drive/MyDrive/wsp_backups
df -h /content | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== 2. Node 20, bubblewrap, Codex $CODEX_VERSION"
if ! command -v node >/dev/null 2>&1 || [ "$(node -v | sed 's/^v\([0-9]*\).*/\1/')" -lt 20 ]; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash - >/dev/null
  sudo apt-get install -y -qq nodejs >/dev/null
fi
sudo apt-get install -y -qq bubblewrap git curl >/dev/null
codex --version 2>/dev/null | grep -qF "$CODEX_VERSION" || sudo npm install -g "@openai/codex@$CODEX_VERSION" >/dev/null
codex --version

echo "== 3. user namespaces for the Codex sandbox"
if [ "$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)" = "1" ]; then
  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0     # until the next reboot
else
  echo "not restricted"
fi

echo "== 4. Python 3.12 environment in /content/venv"
if [ ! -x /content/venv/bin/python ]; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --seed --python 3.12 /content/venv
fi
# shellcheck disable=SC1091
source /content/venv/bin/activate
python --version

echo "== 5. code in $CODE_DIR, branch $BRANCH"
[ -d "$CODE_DIR/.git" ] || git clone -q "$CODE_REPO" "$CODE_DIR"
git -C "$CODE_DIR" fetch -q origin "$BRANCH"
git -C "$CODE_DIR" checkout -q -B "$BRANCH" FETCH_HEAD
git -C "$CODE_DIR" log -1 --format='Code version: %h %s' | cut -c1-110

echo "== 6. dependencies (5 to 10 minutes)"
cd "$CODE_DIR"
bash install.sh 2>&1 | tail -n 4
python - <<'PY'
import importlib.metadata as m
for p in ("vllm", "torch", "transformers", "lm_eval"):
    print(f"  {p} {m.version(p)}")
PY

echo
echo "Done. In every new shell:  source /content/venv/bin/activate && cd $CODE_DIR"
echo "For an agent session:      codex login --device-auth      (once per instance)"
echo "Then, for example:         python pipeline.py --config configs/NAME.toml check --live download setup smoke"
