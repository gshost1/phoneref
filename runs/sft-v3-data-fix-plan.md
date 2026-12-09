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
