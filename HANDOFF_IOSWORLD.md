# Handoff: run phoneref models on iOSWorld (Xcode Simulator Mac)

For Matthew. Goal: score our models on [ljang0/iOSWorld](https://github.com/ljang0/iOSWorld) (26 SwiftUI apps, 133 tasks, simulator only) two ways and bring the traces back.

| Mode | What the model sees | Needs | Expect |
|---|---|---|---|
| **A. Compact (`@eN`)** | our exact training format: `@eN` tree + the 9 tools (`tap/type/swipe/open_app/back/home/ask_user/done/snapshot`) | endpoint with OpenAI **tool calling** | the real test of our models |
| **B. Native `--xml-agent --xml-no-screenshot`** | iOSWorld's own text prompt + its XML tree, model must reply one JSON `{"actions":[...]}` | any `/v1/chat/completions` | baseline only: our SFT'd models were never trained on that JSON format, so a low score is normal |

Code: `phoneref/iosworld_adapter.py` (this repo). iOSWorld's repo is never modified.

## 0. Do not

- **No physical iPhone.** Simulator only. Nothing here touches a real device.
- Don't train on iOSWorld task goals/trajectories as-is: it's a benchmark. Eval traces only, unless George says otherwise.
- Don't commit keys, the iOSWorld dotenv file, or screenshots. Never paste a token in chat or a log.
- Don't serve the model under a name containing `qwen3.5`, `qwen-vl`, `qwen2-vl`, `qwen2.5-vl`, `qwen3-vl`. iOSWorld silently switches those to its Qwen `mobile_use` mode (`llm_action_generator.py: is_qwen_cu_model`), which is neither A nor B. Use `--served-model-name phoneref-4b` (vLLM) or `--alias phoneref-4b` (llama-server). The adapter refuses such names.

## 1. Prerequisites (on your Mac)

- Xcode 26+ with an **iOS 26 simulator runtime** (Xcode → Settings → Platforms → +). Then `sudo xcodebuild -license accept && sudo xcodebuild -runFirstLaunch` if asked.
- Python 3.10+, Node `^20.19 | ^22.12 | >=24`, git.
- A model endpoint (section 3).
- Optional, for iOSWorld's rubric judge only: `OPENAI_API_KEY` (default judge `gpt-5.4-mini`). Skip scoring with `--no-evaluate` / omit `--evaluate`; traces are what we need.

## 2. Install iOSWorld + simulator

```sh
mkdir -p ~/Projects && cd ~/Projects
git clone https://github.com/ljang0/iOSWorld.git
git clone https://github.com/gshost1/phoneref.git halo-hackathon      # private: needs access; branch main
cd iOSWorld
./scripts/setup_env.sh            # creates .venv, installs Appium 3 + xcuitest driver
source .venv/bin/activate

xcrun simctl list devices available | grep "iPhone"
# default device is "iPhone 17 Pro"; if missing:
# xcrun simctl create "iPhone 17 Pro" com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro com.apple.CoreSimulator.SimRuntime.iOS-26-2
xcrun simctl boot "iPhone 17 Pro" 2>/dev/null || true
open -a Simulator

./iphone/bootstrap/bootstrap_ios_apps.sh   # expect: Success: 26 | Failed: 0 | Skipped: 0
```

In a **second terminal**: `appium --port 4723` (leave it running).

## 3. Model endpoint

Anything OpenAI-compatible at `…/v1/chat/completions`. Mode A needs tool calling.

- **vLLM on HF** (Inkling/Qwen): serve with `--served-model-name phoneref-4b --enable-auto-tool-choice --tool-call-parser <the parser for that model>`; BASE=`https://<endpoint>/v1`. Token goes in an env var (`export HF_TOKEN_IOSW=…`, typed by you, not committed); pass its **name** via `--api-key-env HF_TOKEN_IOSW`.
- **Local Mac llama-server** (Qwen3.5-4B GGUF): `llama-server -m <gguf> --alias phoneref-4b --jinja --port 8080`; BASE=`http://127.0.0.1:8080/v1`, no key.

```sh
export BASE=http://127.0.0.1:8080/v1      # your endpoint
export MODEL=phoneref-4b
curl -s $BASE/models | head -c 300       # sanity: endpoint is up
```

## 4. Offline smoke test (no model, no simulator)

```sh
export PHONEREF=~/Projects/halo-hackathon
export PYTHONPATH=$PHONEREF
cd $PHONEREF
python3 -m phoneref.iosworld_adapter convert-xml eval/fixtures/iosworld/clock_alarms.xml   # prints "@e1 Button ..." lines
```

Also after the first real simulator step, convert a real page source and eyeball it against the Simulator screen:
`python3 -m phoneref.iosworld_adapter convert-xml <run-dir>/.../ui.xml`

## 5A. Compact mode (our interface)

Run with **iOSWorld's** Python (it has the Appium client) and our repo on `PYTHONPATH`:

```sh
cd ~/Projects/iOSWorld && source .venv/bin/activate
export PYTHONPATH=$HOME/Projects/halo-hackathon
# export HF_TOKEN_IOSW=...   # only if the endpoint needs a key

python -m phoneref.iosworld_adapter compact \
  --iosworld-root . --task clock-001 \
  --base-url "$BASE" --model "$MODEL" \
  --run-dir results/phoneref-compact/clock-001 \
  --max-steps 50            # add: --api-key-env HF_TOKEN_IOSW   --evaluate (needs judge key)
```

Add `--print-only` first to see the exact `appium_agent.py` arguments. It auto-picks the booted iPhone simulator (override: `--udid`). Outputs: iOSWorld's usual `trajectory.json`, `events.jsonl`, per-step `ui.xml` + screenshots, plus `phoneref_state/<task>.iter0.json` = the full phoneref-format message list (the trace we want).

How it works: it imports iOSWorld's `scripts/appium_agent.py` in-process and swaps in our `@eN` loop. (Plain `--agent-cmd` can't work: iOSWorld only records element rects in `ui.xml` when `--xml-agent` is set, and that flag forces in-process mode.)

## 5B. Native mode (iOSWorld's own `--xml-agent --xml-no-screenshot`)

**Gotcha:** `scripts/run_task_by_id.sh` sources iOSWorld's dotenv file *after* your shell env and only re-protects `--provider/--model`. If that file sets `VLLM_BASE_URL` (the template does), it overrides ours. Edit that file once so `VLLM_BASE_URL=$BASE` (and `VLLM_API_KEY` if needed; `EMPTY` for local).

```sh
cd ~/Projects/iOSWorld && source .venv/bin/activate
export PYTHONPATH=$HOME/Projects/halo-hackathon
python -m phoneref.iosworld_adapter native --iosworld-root . \
  --base-url "$BASE" --model "$MODEL" --task clock-001          # prints env + command (secrets redacted)
python -m phoneref.iosworld_adapter native --iosworld-root . \
  --base-url "$BASE" --model "$MODEL" --task clock-001 --run     # runs it
```

Equivalent by hand: `LLM_PROVIDER=vllm LLM_MODEL=$MODEL VLLM_BASE_URL=$BASE ./scripts/run_task_by_id.sh clock-001 --provider vllm --model $MODEL --xml-agent --xml-no-screenshot`.
Full suite (sequential, no judge): drop `--task` (the adapter prints the `scripts/bootstrap_release.sh --target phone --tasks tasks.json --skip-setup … --no-evaluate` command).

## 6. Order of attack

1. `clock-001` in A, then B (one easy task, ~minutes). Confirm a `trajectory.json` appears and the Simulator actually moved.
2. The 26 easy tasks, mode A, one run-dir each:
   ```sh
   for id in $(python3 -c "import json;print(' '.join(t['name'] for t in json.load(open('tasks.json')) if t['difficulty']=='easy'))"); do
     python -m phoneref.iosworld_adapter compact --iosworld-root . --task $id \
       --base-url "$BASE" --model "$MODEL" --run-dir results/phoneref-compact/$id
   done
   ```
3. Only then the rest. 50-step budget, 360s timeout per task are iOSWorld's defaults.

## 7. Bring traces back

```sh
python -m phoneref.iosworld_adapter collect results/phoneref-compact --out ~/iosworld-compact-$(date +%Y%m%d).tar.gz
```

Keeps `trajectory.json`, `events.jsonl`, `ui.xml`, `phoneref_state/*.json`, eval json; **drops screenshots** (add `--screenshots` only if asked). Then, in the phoneref repo:

```sh
cd ~/Projects/halo-hackathon && git pull && git checkout -b data/iosworld-eval-$(date +%Y%m%d)
mkdir -p eval/iosworld/<model>-<mode> && tar -xzf ~/iosworld-compact-*.tar.gz -C eval/iosworld/<model>-<mode>
git add eval/iosworld && git commit -m "iOSWorld eval traces: <model> <mode>" && git push -u origin HEAD
```

Open a PR; tell George the pass rate (iOSWorld pass = every rubric criterion satisfied) and the number of tasks run. iOSWorld's data is fictional (user "Jordan Avery"), so no PII scrub needed, but check no key leaked into any file.

## 8. Unverified on a simulator: please check and note results

- **V1 `tap` by accessibility id.** We tap `accessibility id` when the id is unique on screen, else `tap_xy` (0-1000). If taps miss, rerun with `--no-ids`.
- **V2 `back`.** Taps a leading nav-bar button named `BackButton` or labelled Back/Cancel/Close, else swipes right from the left edge (SwiftUI back buttons are labelled with the previous title, so the swipe path is likely common). Check on a pushed screen.
- **V3 `type(clear=true / submit=true)`.** Implemented as `\b` × current-value-length and a trailing `\n` through iOSWorld's `type` action (`mobile: type`). Check that text is actually cleared and Return fires; if not, tell George (needs a different mechanism).
- **V4 `swipe` direction** passes straight through to `mobile: swipe`; confirm `up` scrolls content up (finger up).
- **V5 tool-call parsing** from your endpoint (model emits real `tool_calls`; otherwise `done()` is inferred from plain text, which ends the task early).

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `error: model name 'qwen3.5-…' contains 'qwen3.5'` | serve under `phoneref-4b` (section 0) |
| `no booted iPhone simulator found` | `xcrun simctl boot "iPhone 17 Pro"`; `open -a Simulator` |
| Appium not reachable | `appium --port 4723` in a second terminal |
| Tree is empty / no `@eN` lines | the run didn't use `--xml-agent` (use the `compact` command, not a hand-rolled one); check `ui.xml` has `x=`/`width=` attributes |
| Model repeats `Unknown ref` errors | tree changed between turns; fine occasionally, report if it dominates |
| `type action could not run because no keyboard is visible` | model typed without the tap-first; the adapter taps + waits 0.8s first, so the field probably isn't focusable: note task id |
| Native mode ignores our URL | the dotenv override gotcha in 5B |
