#!/usr/bin/env bash
# Sets up a RunPod pod (or any Linux GPU server where you are root) the way the Colab launcher sets up a Colab
# server, so that the same configurations run unchanged and Claude drives the pipeline through the reports repo.
# Only for steps without an agent (evaluations, probe, eval-refs): a pod is an unprivileged Docker container, which
# forbids the Linux user namespaces the Codex sandbox needs, so `check` and agent sessions fail there. Do not turn the
# sandbox off to get around it; run agent sessions on a virtual machine, a dedicated server or Colab (docs/guide.md).
#
#   1. /content on the container disk (the configurations use /content/... paths). RunPod's volume (/workspace)
#      refuses chmod, which git and the pipeline need: it only receives copies of the backups (step 7)
#   2. backups in /content/drive/MyDrive/wsp_backups (there is no Google Drive here)
#   3. the code in /content/chocolatine-wsp, as on Colab (the agent's instructions name that folder)
#   4. the dependencies (install.sh)
#   5. the original model's answers shared by the budget series (reuse_generations_from), from the reports repo
#   6. the controller (remote.py) in the background
#   7. every 10 minutes, a copy of each experiment's latest backup to $VOL/wsp_backups (survives a stopped pod)
#
# Run it in the pod's web terminal:  bash runpod_setup.sh   (download it first, or paste it)
# It asks for the same bundle of keys as the Colab launcher (on the Mac:
#   base64 of {"code": <code deploy key>, "runs": <reports deploy key>}). The keys are read without echo, kept in
# memory, written to disk only while git runs, and never put in the environment of the processes started here.
# Then sign in to Codex once:  codex login --device-auth
set -euo pipefail

VOL="${VOL:-/workspace}"                          # RunPod's persistent volume
CODE_REPO="git@github.com:jpacifico/wsp-harness.git"
RUNS_REPO="git@github.com:jpacifico/wsp-harness-runs.git"
CODE_DIR=/content/chocolatine-wsp
# Caches on the container disk: the volume refuses chmod, which pip and the Hugging Face cache use. Exported, so the
# controller and every process it starts use them too.
export PIP_CACHE_DIR=/root/.cache/pip HF_HOME=/root/.cache/huggingface XDG_CACHE_HOME=/root/.cache

echo "== 1. /content on the container disk"
if [ -L /content ]; then                          # left by a first version of this script (link to the volume)
  rm /content
fi
mkdir -p /content/drive/MyDrive/wsp_backups
FREE_GB=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
echo "Free space for /content: ${FREE_GB} GB"
if [ "${FREE_GB:-0}" -lt 40 ]; then
  echo "WARNING: less than 40 GB free on the container disk (dependencies about 15 GB, models and answers more)."
fi

echo "== 2. keys"
read -rsp "Bundle of keys (the line copied on your Mac): " BUNDLE; echo
KEYS=$(python3 - "$BUNDLE" <<'PY'
import base64, json, sys
b = json.loads(base64.b64decode(sys.argv[1], validate=True))
for k in ("code", "runs"):
    if not base64.b64decode(b[k], validate=True).startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----"):
        sys.exit(f"the '{k}' entry is not an SSH deploy key")
print(json.dumps({"code": b["code"], "runs": b["runs"]}))
PY
) || { echo "Not a valid bundle: copy it again on the Mac."; exit 1; }
unset BUNDLE

git_with() {   # git_with <code|runs> <git args...>: the key exists on disk only while git runs
  local which=$1; shift
  local f; f=$(mktemp); chmod 600 "$f"
  python3 -c 'import base64, json, sys; sys.stdout.buffer.write(base64.b64decode(json.loads(sys.argv[1])[sys.argv[2]]))' "$KEYS" "$which" > "$f"
  GIT_SSH_COMMAND="ssh -i $f -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" git "$@" || { rm -f "$f"; return 1; }
  rm -f "$f"
}

echo "== 3. code in $CODE_DIR"
if [ -d "$CODE_DIR/.git" ]; then
  git_with code -C "$CODE_DIR" pull -q --ff-only
else
  git_with code clone -q "$CODE_REPO" "$CODE_DIR"
fi
git -C "$CODE_DIR" log -1 --format='Code version: %h %s'

echo "== 4. dependencies (5 to 10 minutes)"
cd "$CODE_DIR"
# A package installed by Debian has no RECORD file: pip cannot replace it. Such a package gets a fresh copy in
# /usr/local (which comes first on the path), then the installation is run again.
for attempt in 1 2 3 4 5 6 7 8; do
  if out=$(bash install.sh 2>&1); then
    echo "$out" | tail -n 3
    break
  fi
  pkg=$(echo "$out" | grep -o "Cannot uninstall [A-Za-z0-9_.-]*" | head -1 | awk '{print $3}')
  if [ -z "$pkg" ] || [ "$attempt" = 8 ]; then
    echo "$out" | tail -n 40
    echo "Installation failed: send this output to Claude."
    exit 1
  fi
  echo "  $pkg was installed by Debian: fresh copy in /usr/local, then again"
  pip install -q --ignore-installed "$pkg"
done

echo "== 5. shared answers of the original model (budget series)"
RUNS_TMP=$(mktemp -d)
git_with runs clone -q --depth 1 "$RUNS_REPO" "$RUNS_TMP/runs"
python3 - "$RUNS_TMP/runs" <<'PY'
import gzip, shutil, sys
from pathlib import Path
runs = Path(sys.argv[1])
# reports folder -> experiment root, as in the configurations (reuse_generations_from of the budget series)
for folder, root in [("Qwen3.5-0.8B", "/content/qwen35"), ("Qwen3.5-0.8B-p50b", "/content/qwen35_p50b")]:
    for meta in sorted((runs / folder / "eval_results" / "math").glob("*/original*.meta.json")):
        dst = Path(root) / meta.relative_to(runs / folder)
        gz = meta.with_name(meta.name.replace(".meta.json", ".jsonl.gz"))
        if not gz.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(gz, "rb") as a, open(dst.with_name(gz.name[:-3]), "wb") as b:
            shutil.copyfileobj(a, b)
        shutil.copy(meta, dst)
        print(f"  {dst.with_name(gz.name[:-3])}")
PY
rm -rf "$RUNS_TMP"

echo "== 6. controller"
pkill -f "remote.py" || true
# Only the keys line goes to the controller, on stdin; its environment has no secret
printf '%s\n' "$KEYS" | setsid env -u HF_TOKEN -u GITHUB_TOKEN -u WSP_CONFIG \
  nohup python3 "$CODE_DIR/remote.py" >> /content/remote.log 2>&1 &
unset KEYS
sleep 30
tail -n 20 /content/remote.log
pgrep -f "remote.py" >/dev/null && echo "Controller running." || echo "Controller NOT running: see /content/remote.log"

echo "== 7. copies of the backups on $VOL"
mkdir -p "$VOL/wsp_backups"
pkill -f "wsp_backup_mirror" || true
# plain cp (no chmod): the volume accepts it; a copy goes to a temporary name, then replaces the previous one
cat > /content/wsp_backup_mirror.sh <<'SH'
#!/usr/bin/env bash
dest="$1"
while true; do
  for f in /content/*/wsp_backup.tgz; do
    [ -f "$f" ] || continue
    d="$dest/$(basename "$(dirname "$f")")"
    mkdir -p "$d"
    cp "$f" "$d/wsp_backup.tgz.part" && mv -f "$d/wsp_backup.tgz.part" "$d/wsp_backup.tgz"
  done
  sleep 600
done
SH
setsid nohup bash /content/wsp_backup_mirror.sh "$VOL/wsp_backups" >/dev/null 2>&1 &
sleep 2
pgrep -f "wsp_backup_mirror" >/dev/null && echo "Backup copies running (every 10 min, to $VOL/wsp_backups)." \
  || echo "Backup copies NOT running."

echo
echo "Next, once per pod:  codex login --device-auth"
echo "Then Claude queues the commands (check --live first)."
