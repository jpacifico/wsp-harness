#!/usr/bin/env bash
# Installs the dependencies of the pipeline (once per machine / Colab server).
set -euo pipefail

python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ is required"'
pip install -q vllm "lm_eval[vllm,ifeval]" safetensors huggingface_hub pandas accelerate lingua-language-detector "math-verify[antlr4_13_2]"
# Fast kernels for hybrid linear-attention models (Qwen3.5) in transformers (traces, log-probabilities); optional
pip install -q flash-linear-attention || echo "flash-linear-attention not installed: transformers will use its slower fallback"

# Codex CLI through npm, at the version of the budget series' sessions (0.173.0): the npm package also brings the
# programs Codex needs next to it (its sandbox uses bubblewrap). A lone binary lacks them: its agent cannot run commands.
CODEX_VERSION=0.173.0
if ! command -v codex >/dev/null 2>&1; then
  if ! command -v npm >/dev/null 2>&1 || ! command -v bwrap >/dev/null 2>&1; then
    (apt-get update -qq && apt-get install -y -qq nodejs npm bubblewrap) >/dev/null 2>&1 \
      || echo "nodejs, npm or bubblewrap could not be installed with apt-get: install them, then run this script again"
  fi
  npm install -g "@openai/codex@$CODEX_VERSION" >/dev/null 2>&1 || echo "npm could not install Codex $CODEX_VERSION"
fi
codex --version
echo "Done. Next: codex login --device-auth   (once per machine), then: python pipeline.py all --detach"
