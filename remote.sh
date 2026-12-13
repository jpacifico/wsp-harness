#!/usr/bin/env bash
# Mac side of remote.py: queue a pipeline command for the Colab server, or show what the server reported.
#   ./remote.sh run CONFIG ARGS...   e.g.  ./remote.sh run configs/qwen35_math_p50_astra6_p123.toml check --live download setup smoke
#   ./remote.sh status
set -euo pipefail
cd "$(dirname "$0")"
./sync_runs.sh >/dev/null
case "${1:-status}" in
  run)
    shift; cfg="$1"; shift
    id="$(date +%Y%m%d_%H%M%S)"
    mkdir -p runs/control/queue
    python3 -c 'import json, sys; print(json.dumps({"config": sys.argv[1], "args": sys.argv[2:]}))' "$cfg" "$@" \
      > "runs/control/queue/$id.json"
    git -C runs add control/queue
    git -C runs commit -qm "Queue $id: $cfg $*"
    git -C runs push -q
    echo "Queued $id: $cfg $*" ;;
  status)
    if [ -f runs/control/heartbeat.json ]; then cat runs/control/heartbeat.json; echo; else echo "No heartbeat yet: the controller has not started."; fi
    echo "Queued: $(ls runs/control/queue 2>/dev/null | tr '\n' ' ')"
    for f in $(ls -t runs/control/done/*.json 2>/dev/null | head -5); do
      python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print(d["id"], d.get("config"), " ".join(d.get("args") or []), "-> code", d.get("returncode"), d.get("error", ""))' "$f"
    done ;;
esac
