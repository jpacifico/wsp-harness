#!/usr/bin/env bash
# Installs the dependencies of the pipeline (once per machine / Colab server).
set -euo pipefail

python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ is required"'
pip install -q vllm "lm_eval[vllm,ifeval]" safetensors huggingface_hub pandas lingua-language-detector "math-verify[antlr4_13_2]"
# Fast kernels for hybrid linear-attention models (Qwen3.5) in transformers (traces, log-probabilities); optional
pip install -q flash-linear-attention || echo "flash-linear-attention not installed: transformers will use its slower fallback"

# Codex CLI: through npm, otherwise the Linux binary from GitHub
if ! command -v codex >/dev/null 2>&1; then
  npm install -g @openai/codex >/dev/null 2>&1 || {
    curl -sL -o /tmp/codex.tgz https://github.com/openai/codex/releases/latest/download/codex-x86_64-unknown-linux-musl.tar.gz
    tar xzf /tmp/codex.tgz -C /tmp
    mv /tmp/codex-x86_64-unknown-linux-musl /usr/local/bin/codex
    chmod +x /usr/local/bin/codex
  }
fi
codex --version
echo "Done. Next: codex login --device-auth   (once per machine), then: python pipeline.py all --detach"
