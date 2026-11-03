AUDIT phase. Read AGENTS.md first. You do not change any weight during this phase.

Goal: evaluate Chocolatine on the criteria below, and estimate for each one whether it can be improved by a targeted weight edit.

Criteria:
1. Language consistency (answers in French, does not switch language mid-answer)
2. Loops and unfinished answers
3. Following format instructions
4. Answer length (suited to the request)
5. Register and anglicisms
6. Grammar and spelling

Suggested method: write your own prompt sets in prompts/, have the model answer with `wsp run`, read a sample of the answers, then look in the weights (`wsp diff-summary`, `wsp diff`, `wsp stats`, possibly `wsp trace`) whether each problem seems localized.

Deliverable: write reports/audit.json with this structure:
{"criteria": [one card per criterion], "ranking": [the criteria, from most to least promising]}
Each card: {"criterion": "...", "failure_rate": "x/y prompts", "examples": ["2 short excerpts"], "type": "blockage | gap | unknown", "suspected_location": "layers/modules, or unknown", "estimated_gain": "low | medium | high", "confidence": 0.0 to 1.0, "rationale": "3 sentences at most"}

A "blockage" prevents the model from using a capability it already has (like a loop). A "gap" is a missing capability. "unknown" is an acceptable answer, and honest confidence is better than high confidence. When the file is written, stop.
