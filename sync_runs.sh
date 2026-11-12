#!/usr/bin/env bash
# Mac side: brings the reports sent from Colab (section 6 of the launcher) into runs/.
# runs/ is a clone of the private repo jpacifico/chocolatine-wsp-runs, ignored by this repo.
set -euo pipefail
cd "$(dirname "$0")"
if [ -d runs/.git ]; then
  git -C runs pull -q --ff-only
else
  gh repo clone jpacifico/chocolatine-wsp-runs runs -- -q
fi
git -C runs log -1 --format='Last reports: %s (%cr)'
ls -1 runs | grep -v README.md || true
