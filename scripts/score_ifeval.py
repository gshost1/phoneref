#!/usr/bin/env python3
"""Score IFEval responses with lm-eval's own IFEval code.

stdin: JSON list of {key, prompt, instruction_id_list, kwargs, response}
stdout (last line): JSON {prompt_level_strict_acc, inst_level_strict_acc, prompt_level_loose_acc,
                          inst_level_loose_acc, count}

Run by phoneref.bench via: uv run --no-project --python 3.12 --with 'lm-eval[ifeval]==0.4.13' python this.py
"""

import json
import sys

from lm_eval.tasks.ifeval import utils


def main() -> None:
    rows = json.load(sys.stdin)
    prompt = {"prompt_level_strict_acc": [], "prompt_level_loose_acc": []}
    inst = {"inst_level_strict_acc": [], "inst_level_loose_acc": []}
    for r in rows:
        res = utils.process_results(r, [r.get("response") or ""])
        for k in prompt:
            prompt[k].append(bool(res[k]))
        for k in inst:
            inst[k].extend(bool(x) for x in res[k])
    out = {k: round(sum(v) / max(1, len(v)), 4) for k, v in {**prompt, **inst}.items()}
    out["count"] = len(rows)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
