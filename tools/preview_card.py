"""Preview the Hugging Face model card of an experiment from its folder in the runs repo, without a server.
Usage: python tools/preview_card.py CONFIG RUN_DIR [OUT.md]
It uses report/results.json and the export manifest recorded in it, as `publish` would after `results`. When the
results were gathered before eval-lm finished, the LM Evaluation Harness rows are read again from eval_results/."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_config          # noqa: E402
import steps_eval                         # noqa: E402

cfg = load_config(sys.argv[1])
run = Path(sys.argv[2])
data = json.loads((run / "report" / "results.json").read_text(encoding="utf-8"))
if not data.get("lm_eval"):
    data["lm_eval"] = steps_eval.lm_results(SimpleNamespace(evals=run / "eval_results"))
card = steps_eval.model_card(cfg, data, data["manifest"], run / "wsp_harness")
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(card, encoding="utf-8")
else:
    print(card)
