#!/usr/bin/env bash
# Installs the dependencies of the pipeline (once per machine / Colab server).
set -euo pipefail

python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ is required"'
# Versions pinned to those of the runs of 2026-12-19 (the full list of that environment, 241 packages, is in
# docs/results/env/2026-12-19-lambda-h100-pip-freeze.txt). Until then nothing was pinned: `kernels` 0.19.3
# (2026-12-16) and flash-linear-attention 0.6.2 (2026-12-18) came out between two series of sessions, and with them
# the model's layers fetch compiled kernels from the Hugging Face Hub at first use (see `smoke` in steps_setup.py).
# WSP_UNPINNED=1 installs the latest versions instead.
if [ "${WSP_UNPINNED:-0}" = "1" ]; then
  pip install -q vllm "lm_eval[vllm,ifeval]" safetensors huggingface_hub pandas accelerate lingua-language-detector "math-verify[antlr4_13_2]"
  pip install -q flash-linear-attention || echo "flash-linear-attention not installed: transformers will use its slower fallback"
else
  pip install -q "vllm==0.35.0" "torch==2.14.0" "transformers==5.25.1" "lm_eval[vllm,ifeval]==0.4.13" "safetensors==0.8.0" \
    "huggingface_hub==2.8.0" "tokenizers==0.23.3" "accelerate==1.16.0" "pandas==3.1.2" "lingua-language-detector==2.2.0" "math-verify[antlr4_13_2]==0.9.0"
  # Fast kernels for hybrid linear-attention models (Qwen3.5) in transformers (traces, log-probabilities); optional
  pip install -q "flash-linear-attention==0.6.2" "kernels==0.19.3" || echo "flash-linear-attention not installed: transformers will use its slower fallback"
fi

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
