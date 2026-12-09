# SFT v3 Data Fix Plan (Scoping)

**Created:** 2026-12-09  
**Branch:** `feat/sft-v3-data-fix` (based on `feat/iosworld-6model-eval` @ `bce4af4`)  
**Status:** In progress (scoping only — $0 spent, no training or GPU launches)

## Context & Problem Statement
iOSWorld 133-task evaluation judged by `gpt-5.4-mini` (532/532 trajectories, `$7.30` judge run) shows both fine-tuned models regressed vs. base (`runs/iosworld-results-2026-12-07.md`):
- **Inkling-2-Mini base:** 14/133 pass (10.5%, mean rubric 0.307)
- **Inkling-2-Mini v2 (SFT LoRA merged into NVFP4):** 9/133 pass (6.8%, mean rubric 0.242)
- **Qwen3.5-4B base:** 5/133 pass (3.8%, mean rubric 0.103)
- **Qwen3.5-4B SFT (bf16):** 5/133 pass (3.8%, mean rubric 0.238)

Primary triage findings from iOSWorld runs:
1. **`type(clear=True, submit=False)` regression:** SFT models set `clear=True` on 95.3% (Inkling v2) / 100.0% (Qwen SFT) of `type` calls and `submit=True` on 3.5% / 0.0% (vs. Inkling base: 57.5% clear / 23.3% submit). On iOSWorld, `clear` drops keyboard focus -> `"no keyboard is visible"` errors (Inkling v2: 142 type errors / 119 no-keyboard; Qwen SFT: 114 / 100; Inkling base: 13 / 11).
2. **Premature `done` and false give-ups:** Qwen SFT returned non-null `done` on 35 tasks (26 non-give-up completions, 9 give-ups) yet only 5/133 passed; several give-ups falsely claimed installed apps (MegaMart, CalTrack, MyBank) were missing.

---

*(Sections 1–4 appended below as investigation completes.)*

## 1. SFT Generators, Datasets, and Recipes Located

Both fine-tuned models (**Inkling-2-Mini v2** and **Qwen3.5-4B SFT**) were trained on the **exact same v2 PhoneRef + Glaive dataset** (4,652 rows), differing only by a Qwen3.5 chat-template normalization pass on multi-turn Glaive rows.

### Data Pipeline & Source Code
| Component | Path | Role |
|---|---|---|
| Parametric task & optimal-trace generator | `phoneref/generator.py` | Generates 4,500 train + 200 eval tasks (28 train categories + 3 held-out eval categories), runs deterministic `_Ctx` / `_SOLVERS` against `iPhoneSimulator`, filters loops/failures, outputs `train_sft.jsonl` / `eval_sft.jsonl`. |
| Stateful iOS accessibility simulator | `phoneref/sim/simulator.py` | 11 apps + held-out `Clock` + `compact_alt` layout; already supports focusing text fields via `tap(ref)` (`_kb = True` at lines 319–320). |
| Tool schema & validator | `phoneref/schema.py` | 9 tools (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`); `validate_tool_call` normalizes `type` to `{ref, text, clear, submit}` with defaults `clear=False, submit=False`. |
| System prompt & message builder | `phoneref/chat.py` | `SYSTEM_PROMPT`, `build_sft_messages`, `build_inference_messages` (`reasoning_effort="none"`). |
| LLM phrasing enrichment | `phoneref/enrich.py` | Rewords task instructions with `z-ai/glm-5.4` (OpenRouter / Nebius); v2 ran OpenRouter PrimeIntellect `z-ai/glm-5.4` (`$1.07`, 3,621/4,468 reworded, 847 reverted, 0 overlap with eval). |
| General tool-use slice (anti-forgetting) | `phoneref/glaive.py` | Converts & decontaminates `glaiveai/glaive-function-calling-v2` (pinned rev `e7f4b645…`) against BFCL + IFEval; v2 used `--n 400` (240 call / 100 no-call / 60 chat). |
| Halo exporter & curation | `phoneref/halo_export.py` | Deduplicates `<=2` per `(instruction, ask_policy)`, 10% per-category cap, mixes `--extra-rows`, outputs `train-mix.jsonl` + `manifest.json`. |
| Render-parity gate | `scripts/check_sft_render.py` | Verifies 0 template failures and exact train/serve prefix parity for both Inkling-2-Mini and Qwen3.5-4B. |

### Exact v2 Training Artifacts Verified (Read-Only)
- **HF dataset source:** `gshost1/phoneref-ios-sft@fb3407a93ee3a65457795a8504a6f7a796840ac8` (`enriched_sft.jsonl`, 4,468 grade-passed rows).
- **Modal volume (`phoneref-runs`, read-only verified via `modal volume ls/get`, `$0`):**
  - Dataset dir: `data/1fc98469f89d8b79/halo/` — `train-mix.jsonl` (37.35 MB, **4,652 rows**: 4,252 curated PhoneRef + 400 Glaive, sha256 `544f0e47…`, 11.19M Inkling tokens, max 5,596 tokens) and `eval.jsonl` (200 rows).
  - Inkling v2 checkpoint: `ckpt/phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173` (LoRA r=16, alpha=32, attention projections only).
  - Inkling v2 log: `logs/phoneref-sft-full-mix-20261204-073844-v2.log` (365 KB).
  - Merged models on volume: `models/inkling-v2-nvfp4`, `models/inkling-v2-gguf`, `models/qwen35-4b-sft-bf16`, `models/qwen35-4b-sft-gguf`.
- **Training recipes & launchers:**
  - **Inkling-2-Mini v2:** `recipes/phoneref-sft-full-mix.yaml` launched via `scripts/modal_halo.py::train` on Modal 1× H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).
  - **Qwen3.5-4B SFT:** `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` launched via `scripts/hf_halo_sft.py` on HF Jobs 1× H200 (`hopper-1.3.0` + overlay of `whitecircle/halo@71fadc48…` for the Hopper gated-delta backward fix). `scripts/hf_halo_sft.py prep` normalized 245 multi-user-turn Glaive rows (keeping system + turns from the last user query) so all 4,652 rows passed Qwen3.5 serve-prefix parity (11.33M Qwen tokens).
  - **Inkling NVFP4 surgical merge:** `scripts/merge_inkling_nvfp4.py` (CPU-only streaming safetensors merge of the 120 BF16 attention tensors; invoked by `scripts/modal_iosworld_build.py::merge_inkling_v2` on Modal or Job A on HF Jobs `cpu-xl`).

---

## 2. Quantitative Audit of v2 Training Data & iOSWorld Failure Mechanisms

Measured directly from Modal `phoneref-runs/data/1fc98469f89d8b79/halo/train-mix.jsonl` (4,252 PhoneRef rows / 27,857 tool calls + 400 Glaive rows) and `eval.jsonl` (200 PhoneRef rows / 1,349 tool calls):

### 2.1 `type` Tool Distribution in v2 Training Data
| Metric | v2 `train-mix.jsonl` (PhoneRef, n=4,252) | v2 `eval.jsonl` (n=200) | Real iOS traces (`data/real_ios/traces/`, n=30) |
|---|---:|---:|---:|
| Rows with `>=1` `type` call | 2,841 / 4,252 (66.8%) | — | — |
| Total `type` calls | **6,339** | 371 | 17 |
| `clear=True` | **6,241 (98.45%)** | 369 (99.46%) | **3 (17.6%)** |
| `clear=False` (or omitted) | **98 (1.55%)** *(only `mail_reply`)* | 2 (0.54%) | **14 (82.4%)** |
| `submit=True` | **112 (1.77%)** *(only `mail_search_retrieval`)* | 2 (0.54%) | 1 (5.9%) |
| `submit=False` (or omitted) | **6,227 (98.23%)** | 369 (99.46%) | 16 (94.1%) |
| `type` immediately preceded by `tap` on the input field | **0 / 6,339 (0.00%)** | **0 / 371 (0.00%)** | — |
| `type` preceded by any `tap` (e.g., Compose/Add/Search button) | 2,316 (36.54%) | 123 (33.15%) | 13 (76.5%) |
| `type` preceded by another `type` / `open_app` / `back` | 3,220 / 745 / 58 | 220 / 28 / 0 | 1 / 1 / 1 |
| Target field had pre-existing non-empty `val=` | 919 (14.50%) *(807 Calendar Date/Starts/Ends + 112 Mail placeholder `val="Search"`)* | 192 (51.75%) | — |
| Target field was empty (or placeholder only) | **5,532 (87.27%)** *(5,420 empty + 112 Mail placeholder)* | 179 (48.25%) | — |
| Search-field `type` calls (`SearchField` 1,072 + Spotlight `TextField "Search"` 121) | 1,193 (28.1% of rows) | 38 | — |
| Search-field `type` calls with `submit=True` | **112 / 1,193 (9.39%)** | 2 / 38 (5.26%) | — |

**Exact code root cause (`phoneref/generator.py`):**
- Line 1353–1354: `def type(self, text: str, *, clear: bool = True, submit: bool = False, **kw)` hardcodes `clear=True, submit=False` and NEVER taps the field first.
- Line 1441–1442: `def search(self, query: str, *, submit: bool = False, **kw)` defaults `submit=False`.
- Across all 30 solvers, only **one** call passes `clear=False` (`_solve_mail_reply` line 1787, 98 rows) and only **one** passes `submit=True` (`_solve_mail_search` line 1757, 112 rows).

### 2.2 Direct Trace Audit of iOSWorld `type` Errors (Important Refinement to Earlier Triage)
Inspecting all 532 `phoneref_state/*.json` traces in `runs/iosworld-artifacts/` (read-only) refines the earlier triage hypothesis and uncovers a **compound failure** with three distinct pieces:
1. **100% of iOSWorld `type` errors on both SFT models targeted NON-INPUT elements (0 targeted a `TextField`/`SearchField`/`TextView`):**
   - `qwen35-4b-sft-bf16` (114 type errors): `Button` 91 (e.g., `Search` 24, `Add` 18, `Done` 14, unlabeled 12), `PickerWheel` 9, `Icon` 8, `MISSING_REF` 6 — **0 on real input fields**.
   - `inkling-v2-nvfp4` (142 type errors): `Button` 120 (`Done` 27, `Browse` 18, `Transfer` 13, `Blocked` 10, `Search` 6, `Close` 6), `PickerWheel` 15, `MISSING_REF` 7 — **0 on real input fields**.
   - `inkling-base` (13 type errors): only 11 on `Button`, 2 on `TextField` (WDA timeout/focus) — **10× fewer non-input `type` calls** than Inkling v2.
   - **Mechanism:** Because `iosworld_adapter.tool_call_to_actions` translates `type(ref, ...)` into `[tap(el), wait(0.8), optional "\b"*len(val), type(text)]`, calling `type` directly on a `Button` (such as a `Search` tab/icon, `Done`, `Browse`, `Reset`, or a `PickerWheel`) taps a non-editable control that never opens the iOS keyboard, causing `Error: type action could not run because no keyboard is visible`. Because v2 SFT never demonstrated `tap(field) -> type(field)` (0/6,339) and trained the model to jump straight to `type` after `open_app` or a button tap, both SFT models over-emit `type` onto buttons/pickers.
2. **Search queries silently failed to execute (`submit=False`):**
   - On succeeded search-like `type` calls in iOSWorld: `qwen35-4b-sft-bf16` sent `submit=True` on **0 / 119 (0.0%)**, `inkling-v2-nvfp4` on **12 / 210 (5.7%)**, vs. `inkling-base` **33 / 134 (24.6%)**.
3. **Unnecessary `clear=True` broke real-iOS replay & sent spurious backspaces on placeholders:**
   - In iOSWorld, `clear=True` triggered `\b * len(el.value)` on **105/105** (Qwen SFT) and **174/175** (Inkling v2) fields that had `val != label` (often placeholder text like `val="Search MegaMart"`).
   - In real-iOS trace replay (`runs/failure-forensics-2026-12-06.md` §2), `clear=True` on empty fields caused the #1 strict-replay regression (`type` step accuracy dropped `4/17 -> 1/17` on Inkling and `5/17 -> 1/17` on Qwen).

### 2.3 `done` Tool & Give-Up Audit in v2 Training Data vs. iOSWorld Judge Results
| Metric | v2 `train-mix.jsonl` (n=4,252) | v2 `eval.jsonl` (n=200) |
|---|---:|---:|
| Total `done` calls | 4,252 | 200 |
| Explicit verify `snapshot` right before `done` | **0 (0.00%)** | **0 (0.00%)** |
| Tool immediately before `done` | `tap` 3,698 (87.0%), `ask_user` 430 (10.1%), `swipe` 124 (2.9%) | `tap` 173, `ask_user` 26, `swipe` 1 |
| User-declined safety cancellation `done` (`ask_user -> done`) | 430 (10.1%) *(270 delete_event_cancel, 117 delete_contact cancel, 43 send_external_email cancel)* | 26 (13.0%) |
| Honest give-up / missing-app / check-app-list examples | **0 (0.00%)** | **0 (0.00%)** |
| `done` called after an `ERROR:` observation | 0 | 0 |

**Judged iOSWorld `done` failures (`runs/iosworld-artifacts/.judge-run/results/`):**
- **`qwen35-4b-sft-bf16` (35 `done` calls -> 5 pass / 30 fail):**
  - **23 non-give-up premature/wrong `done`s:** Model stopped after completing only the read/search half of a multi-part task or without verifying the mutation (e.g., `cinephile-001` reported rating without adding to Wishlist; `cityride-001` reported fare without confirming ride; `clouddrive-001` named file without starring; `freshcart-001` never verified cart; `clock-001` set `3:40 AM` instead of `6:45 AM`; `mem-005`/`mem-009`/`mem-016` reported analysis without sending message/updating note).
  - **7–9 give-ups (depending on regex), including 5 false "app not installed" give-ups:** `megamart-001` ("MegaMart is not available"), `mem-023` ("No apps named MegaMart or MyBank"), `multi-080` ("CalTrack is not installed"), `multi-088` ("CalTrack and Notes apps are unavailable"), `mybank-003` ("No Mail app found") — all installed on the simulator.
- **`inkling-v2-nvfp4` (15 `done` calls -> 8 pass / 7 fail; +1 pass on timeout = 9/133):**
  - **4 non-give-up premature `done`s:** `cinephile-001` (Wishlist not actually added), `cloudslides-002` (edit not verified saved), `multi-036` (stopped mid multi-app chain, skipped Weather + CityRide), `mybank-003` (missing memo & confirmation).
  - **3 give-ups:** `clouddrive-001` (empty snapshot), `freshcart-001` (partial), `multi-017` (Clock PickerWheel not editable).
- **Root cause in v2 data:** Zero trajectories verify end state before `done`, zero trajectories cover multi-part read+act+verify chains with explicit end-state verification, and zero trajectories show discovering an app not visible on Home page 1 (or checking the full app list/App Library/Spotlight before concluding an app is missing).

---

## 3. Proposed SFT v3 Data Fix & Computed Before/After Stats

### 3.1 Concrete Generator & Simulator Changes
1. **Focus-before-type (`tap -> type`) & never `type` on non-inputs (`phoneref/generator.py` `_Ctx.type`):**
   - Change `_Ctx.type(self, text, *, clear: bool | None = None, submit: bool = False, **kw)` so that before calling `type`, it calls `self.do("tap", {"ref": ref})` and re-locates the element ref (`ref = self.find_ref(**kw)`) in the refreshed snapshot — skipping the pre-tap **only** when the field is already auto-focused (specifically `mail_reply`'s `Message Body`, ~98 rows, so strict real-iOS replay on `mail_reply` is not penalized).
   - Add an explicit system-prompt rule in `phoneref/chat.py` (or keep `SYSTEM_PROMPT` unchanged for fair comparison — **recommended: keep `SYSTEM_PROMPT` unchanged** so v3 isolates the data fix and stays 100% drop-in compatible with `phoneref-iosworld-eval`).
2. **Smart `clear` only when a field has real pre-existing text (`phoneref/generator.py` `_Ctx.type`):**
   - Default `clear: bool | None = None`: inspect `el = self.snap.refs[ref]` and set `clear=True` **only** when `el.value` is non-empty, `el.value != el.label`, and `el.value.lower() not in {"search", "search maps", "search for a city or airport"}`.
   - Also fix `phoneref/sim/simulator.py:744` (or filter `"Search"` as a placeholder) so Mail's `SearchField` placeholder `val="Search"` never triggers `clear=True`.
3. **`submit=True` on all search and submit-on-return fields (`phoneref/generator.py` `_Ctx.search` & `_Ctx.type`):**
   - Default `_Ctx.search(..., submit: bool = True)` and set `submit=True` automatically when `el.kind == "SearchField"` or Spotlight's `TextField "Search"`.
   - Keep `submit=False` on multi-field form inputs (`TextField` / `TextView` in Calendar, Contacts, Mail compose, Notes, Reminders, Messages).
4. **Post-mutation verification step before `done` (`phoneref/generator.py` `solve_task_optimally`):**
   - On every executed (non-cancelled) mutation task (all 21 mutation categories), emit a post-action `ctx.snapshot()` verification step right before `ctx.done(...)` (confirming the final screen reflects the saved/deleted/toggled state). Read-only retrieval tasks and user-declined cancellations already observe the answer/decline on the last turn and call `done` directly.
5. **Four targeted new v3 categories (+650 generated -> ~620 curated rows; zero overlap with `IOSWORLD_APPS`):**
   - **`honest_giveup_missing_app` (+180 rows, `ask_policy="forbidden"`):** User requests a genuinely uninstalled app from a non-iOSWorld list (`Spotify`, `Slack`, `Notion`, `Venmo`, `Uber`, `WhatsApp`, `Discord`, `Strava`, `Duolingo`, `Instagram` — verified 0 overlap with all 26 `IOSWORLD_APPS`). Simulator adds Home Screen Page 2 / App Library (`swipe("left")` from Home, matching the existing `"Page 1 of 2"` indicator at `simulator.py:503`) + Spotlight app search returning `"No results"`. Trajectory checks Home Page 1 -> swipes left to Page 2 / App Library -> searches Spotlight -> confirms absent -> calls `done("Checked Home Screen pages, App Library, and Spotlight; <App> is not installed on this iPhone...")`.
   - **`app_discovery_open` (+180 rows, positive contrast pair to `honest_giveup_missing_app`):** Target installed stock app is placed on Home Page 2 / App Library (not visible on Page 1); trajectory swipes left / searches Spotlight (or uses `open_app`) -> finds the app -> executes the task -> verifies -> `done`. Directly eliminates Qwen SFT's false `"MegaMart/CalTrack/MyBank is not installed"` give-ups.
   - **`reveal_input_and_edit` (+160 rows):** Two sub-variants: (a) screens where a `Button` (`Search`, `Edit`, `Add`) must be tapped first to reveal an input field before `tap(field) -> type(field)` (counters the 114/142 non-input `type` errors), and (b) editing an existing pre-filled Contact/Note or replacing an existing query in a `SearchField` (`clear=True, submit=True` and `clear=True, submit=False`), populating all 4 `(clear, submit)` combinations so the model never correlates `clear=True` with `submit=False`.
   - **`multipart_read_act_verify` (+130 rows):** Two-part tasks ("Find X in App A, update/create Y in App B, and confirm it appears") that require completing both subgoals and verifying before `done` — counters premature `done` after the read half (`cinephile-001`, `cityride-001`, `clouddrive-001`, `mem-005`/`009`/`016`).
6. **General tool-use mix bump (`phoneref glaive-slice`):**
   - Increase decontaminated Glaive v2 slice from **400 -> 800 rows** (480 call / 200 no_call / 120 chat; `$0`, Apache-2.0) to mitigate Inkling v2's BFCL B1/B2 regression (-9.2 pts).

### 3.2 Computable Before/After Statistics (Verified by Dry-Run Without Training)
We dry-ran rules 1–4 in-memory against all **4,468** generated seed-42 train tasks (`phoneref/generator.py` + `iPhoneSimulator`, `$0`, no repo files modified):
- **Grader pass rate:** **4,468 / 4,468 (100.0%)** passed every check (including `no_tool_loops` and state-diff checks).
- **Existing rows modified:** **3,658 / 4,468 (81.9%)** change (`2,922` have `>=1` `type` call; `3,050` are executed mutations getting a verify `snapshot`; `810` non-search retrieval / cancel rows stay unchanged).
- **Sequence length safety:** max steps = **21** (under `eval_runner.py` cap of 25); max JSON row size = **23,709 chars** (projected **~7,242 tokens**, safely under Halo's `max_length: 8192` packing limit).

| Metric | v2 `train-mix.jsonl` (Measured) | v3 Existing Cats Only (Dry-Run Measured) | v3 Full Proposed Mix (Projected w/ +620 New + 800 Glaive) |
|---|---:|---:|---:|
| Total rows (PhoneRef + Glaive) | **4,652** (4,252 + 400) | 4,161 raw / ~4,252 enriched | **~5,672** (~4,872 + 800) |
| PhoneRef rows changed vs v2 | — | 3,658 / 4,468 raw (81.9%) | ~3,480 modified + ~620 new + ~772 unchanged |
| `ask_policy=required` share (PhoneRef) | 1,425 / 4,252 (33.5%) | 1,395 / 4,161 (33.5%) | 1,425 / 4,872 (**29.2%**) |
| Total `type` calls | 6,339 | 6,298 | ~7,350 |
| `type` with `clear=True` | **98.45%** (6,241) | **12.81%** (807) | **~13.5%** (~990: Calendar + edit/re-search) |
| `type` with `submit=True` | **1.77%** (112) | **18.36%** (1,156) | **~22.5%** (~1,650: 100% of search fields) |
| `(clear, submit)` quadrant coverage | 3/4 (missing `T,T`; 96.7% `T,F`) | 3/4 (`F,F` 68.8%, `F,T` 18.4%, `T,F` 12.8%) | **4/4** (`F,F` ~64%, `F,T` ~22%, `T,F` ~13%, `T,T` ~1%) |
| `type` preceded by `tap` on the input field | **0.00%** (0/6,339) | **98.4%–100.0%** *(98.4% skipping auto-focused `mail_reply`)* | **~98.6%** |
| `done` preceded by verify `snapshot` | **0.00%** (0/4,252) | **66.67%** (2,774/4,161; 100% of executed mutations) | **~66.0%** (100% of executed mutations) |
| Honest give-up (after checking app list) rows | **0** (0.0%) | 0 | **~180** (3.7% of PhoneRef) |
| App discovery (Page 2 / App Library) contrast rows | **0** (0.0%) | 0 | **~180** (3.7% of PhoneRef) |
| Mean steps per PhoneRef row | 6.55 | 8.75 | ~8.85 |
| Total tokens (Inkling / Qwen) | 11.19M / 11.33M | ~12.7M *(1.137× JSON chars)* | **~14.7M / ~14.9M** (~1.31× v2) |
| Optimizer steps (1 epoch, 65.5k packed tok/step) | 173 / 172 | ~196 | **~227 / ~226** |

*Note on enrichment:* Existing 4,252 rows can reuse v2's cached GLM-5.4 reworded instructions by matching `(category, metadata/original_instruction)` (`$0`). Only the ~650 new rows optionally need GLM-5.4 rewording (`~$0.15–$0.25` on OpenRouter), or can ship with multi-template phrasing (`$0`).

---

## 4. Historical Costs/Times & v3 Retrain Estimates

### 4.1 Confirmed v2 Historical Actuals
Sources: `modal billing report --start 2026-12-04 --end 2026-12-09 --resolution h` (read-only, `$0`), `modal billing rates`, Modal log `logs/phoneref-sft-full-mix-20261204-073844-v2.log`, `runs/qwen35-4b-sft.md`, and `runs/inkling-overnight-results.md`.

| Run | Platform & Hardware | Confirmed Rate | Wall / Train Time | Confirmed Cost | Source |
|---|---|---|---:|---:|---|
| Inkling v2 `prep` | Modal CPU (8 CPU, 16 GiB) | `$0.51/h` | ~2.5 min | **$0.02** (`$0.022`) | Modal billing `ap-hClLwSvLp2…` |
| Inkling v2 5-step smoke | Modal 1× H200 (16 CPU, 128 GiB) | `$6.77/h` *(H200 $4.99 + CPU $0.76 + RAM $1.02)* | 4m 08s | **$0.46** (`$0.457`) | Modal billing `ap-h3b4W48Yjm…` |
| **Inkling v2 full-mix SFT** (173 steps, 11.19M tok) | Modal 1× H200 (16 CPU, 128 GiB) | **`$6.77/h`** | **72m 42s** (`train_runtime=4,322 s`, 25.0 s/step incl. evals) | **$8.27** (`$2.40 + $5.87`) | Modal billing `ap-tKVQzGGTpG…` + `v2-train.log` |
| **Inkling v2 NVFP4 merge** (`scripts/merge_inkling_nvfp4.py`) | Modal CPU (4 CPU, 16 GiB) / HF `cpu-xl` | `$0.32/h` (Modal) / `$1.00/h` (HF) | ~1.7 min (1m 39s on HF) | **$0.01** (`$0.0088` Modal) / **$0.03** (HF) | Modal billing `ap-QJHRsi0i1Z…` / `inkling-overnight-results.md` Job A |
| Optional: Inkling v2 IQ4_XS GGUF | Modal RTX-PRO-6000 (8 CPU, 64 GiB) | `$4.28/h` | ~5.4 min | **$0.39** (`$0.387`) | Modal billing `ap-En53RuSqam…` |
| **Qwen3.5-4B full-mix SFT** (172 steps, 11.33M tok) | HF Jobs 1× `h200` (`cioran123`) | **`$5.00/h`** | **23m 34s** (`1,406 s` run, `1,201 s` train) | **$1.96** (`$2.68` incl. smoke + sanity) | `runs/qwen35-4b-sft.md` job `6b14f04c…` |
| Qwen3.5-4B BF16 merge + GGUF export | HF Jobs `cpu-upgrade` (8 vCPU, 32 GiB) | `$0.03/h` | ~10–25 min *(unconfirmed)* | **~$0.01–$0.02** | `scripts/hf_qwen35_export.py` |
| v2 GLM-5.4 instruction rewording (4,468 rows) | OpenRouter PrimeIntellect `z-ai/glm-5.4` | API tokens | — | **$1.07** | `TASKS.md:63` |

### 4.2 Projected v3 Retrain + Merge Cost & Time (~14.7M tokens, ~227 steps = 1.31× v2)
| Step | Platform & Hardware | Est. Wall Time | Est. Cost (Expected / Range) | Notes |
|---|---|---:|---:|---|
| 1. v3 data prep + render gate | Modal CPU (`modal_halo.py::prep`) | ~3 min | **$0.03** | Zero GPU; builds `train-mix.jsonl` + checks Inkling parity |
| 2. Optional: GLM-5.4 rewording (650 new rows only) | OpenRouter `z-ai/glm-5.4` | ~5 min | **$0.00** *(templates/cache)* or **$0.20** *(reword new)* | Reuse v2 enriched instructions for existing 4,252 rows |
| 3. **Inkling-2-Mini v3 SFT** (1 epoch, ~227 steps) | Modal 1× H200 (`$6.77/h`) | **~95 min** (1h 35m) | **$10.85** (`$10.00–$12.00`) | Linear scale `1.31×` from `$8.27`; optional 5-step smoke `+$0.46` |
| 4. **Inkling v3 NVFP4 merge** (`merge_inkling_nvfp4.py`) | Modal CPU (`modal_iosworld_build.py`) | **~2 min** | **$0.01** (`$0.03` on HF `cpu-xl`) | CPU-only streaming merge; optional IQ4_XS GGUF `+$0.39` |
| 5. **Qwen3.5-4B v3 SFT** (1 epoch, ~226 steps) | HF Jobs `Sberm` 1× `h200` (`$5.00/h`) | **~31 min** | **$2.58** (`$2.40–$3.00`) | Linear scale `1.31×` from `$1.96` (`~$3.50` if run on Modal H200); update `BUCKET` in `scripts/hf_halo_sft.py` from `cioran123` to `Sberm` |
| 6. Qwen3.5-4B v3 BF16 merge + upload | HF Jobs `Sberm` `cpu-upgrade` (`$0.03/h`) | ~15 min | **$0.01–$0.02** | Needed for vLLM BF16 serving |
| **Total retrain + merge (both models)** | **Modal + HF Jobs (can run in parallel)** | **~2h 10m compute (~1h 40m parallel wall)** | **~$13.50** (`$12.50–$15.50`; `+$0.80` w/ smokes) | **Zero eval sweeps included** |

*Reference for post-train validation (not included in retrain total above):*
- Local PhoneRef 3-seed + real-iOS replay + BFCL/IFEval smoke: ~$1.00–$1.50 (Inkling on `rtx-pro-6000` ~20 min + Qwen on `l4x1` ~15 min).
- Full 133-task iOSWorld re-sweep + `gpt-5.4-mini` judge for both v3 models: `~$13.00` (Inkling `rtx-pro-6000`) + `~$2.85` (Qwen `l4x1`) + `~$3.65` (judge) ≈ **`~$19.50`** — or run a **27-task `single_app` gate** first (~`$4.00` total) before committing to the full 133-task sweep.

### 4.3 Unconfirmed Items & Risks
1. **Remaining credit balances:** Live remaining Modal workspace credits and `Sberm` HF Jobs balance were not queried / are not stored in the repo.
2. **`Sberm` HF `h200` availability:** Prior Qwen3.5-4B SFT ran on the now-locked `cioran123` account; `Sberm` has only been confirmed on `l4x1` and `rtx-pro-6000`. If `Sberm` cannot launch `h200`, Qwen3.5-4B v3 SFT can run on Modal `H200` instead (`~$3.50`, `+$0.92` vs HF) using the same `hopper-1.3.0` + `whitecircle/halo@71fadc48` overlay.
3. **Exact prior Qwen BF16 export wall time:** Not recorded in `runs/`; estimated at 10–25 min on `cpu-upgrade` (`$0.03/h`, negligible cost).
4. **Exact v3 packed token count:** Projected from exact dry-run JSON character expansion (`1.137×` on existing rows) + estimated `3.0k` tokens/row on 620 new rows; exact tokenizer counts will be verified locally by `scripts/check_sft_render.py` (`$0`) before launching any GPU.
5. **iOSWorld adapter note (complementary, `$0`):** Because `iosworld_adapter.py:321` triggers `\b * len(el.value)` whenever `clear=True and el.value != el.label`, fixing `clear` in v3 training data fixes both the model policy and real-iOS replay; additionally checking/hardening placeholder handling in `iosworld_adapter.py` would further protect against placeholder backspaces on unseen apps.
