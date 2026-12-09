# SFT v3 Dataset & Launcher Independent Audit

- **Auditor:** Gemini 4 Neon (`high`)
- **Worktree:** `/home/george/.t3/worktrees/halo-hackathon/feat-sft-v3-data-fix-4bb453e55df6cd63`
- **Branch:** `feat/sft-v3-data-fix`
- **Status:** In progress — starting Check 1 (Schema, Structure & Leakage)

---

## Check 1: Schema, Structure & Leakage (`data/sft-v3/halo/` & `data/sft-v3/halo-qwen35/`)

### 1.1 Manifest & SHA-256 Verification
- **`data/sft-v3/halo/`:** **PASS (8/8 files match `manifest-v3.json` sha256 + row counts exactly):**
  - `train.jsonl` (4,949 rows, `4ccc1551898a`), `train-mix.jsonl` (5,749 rows, `e963fb9bf3d7`), `train-500.jsonl` (500 rows, `1d2b2d73985e`), `eval.jsonl` (200 rows, `ded3a43d0d97`), plus all 4 sub-manifests (`manifest-full.json`, `manifest-500.json`, `manifest-mix.json`, `glaive-slice.manifest.json`).
- **`data/sft-v3/halo-qwen35/`:** **PASS (with expected normalization provenance):**
  - `manifest-qwen35.json` matches all 3 JSONL files exactly (`train-mix.jsonl` `e87b767cd961` with `rows_changed=499`, `train-500.jsonl` `1d2b2d73985e`, `eval.jsonl` `ded3a43d0d97`), and every `source_sha256` matches `manifest-v3.json` verbatim.
  - Note: `halo-qwen35/manifest-v3.json` is an unmodified provenance copy from `halo/`, so its `files.train-mix.jsonl.sha256` records the pre-normalized source hash (`e963fb9bf3d7`), while `manifest-qwen35.json` records the normalized file hash (`e87b767cd961`). We verify in Check 4 that `hf_halo_sft.py` handles this pairing accurately.

### 1.2 JSON Validity, Roles, Tool Calls & Values
- Checked all 7 JSONL files (`halo/{train-mix,train-500,train,eval}.jsonl` and `halo-qwen35/{train-mix,train-500,eval}.jsonl`):
  - **0** JSON parse errors, **0** NaN/Inf values, **0** invalid roles, **0** empty assistant/user/tool/system turns, **0** malformed tool calls, **0** undefined tool names, **0** invalid JSON arguments.
  - Every row has exact top-level keys `('messages', 'reasoning_effort', 'tools')`; all 44,508 (`halo/train-mix`) and 44,201 (`halo-qwen35/train-mix`) tool call `arguments` are valid JSON-object strings.
  - Qwen3.5 normalization converted 6,596 user turns → 5,749 (strictly 1 user turn per row across all 5,749 rows; 499 multi-turn Glaive rows truncated to last user query while preserving system prompt).

### 1.3 Duplicates Within `train-mix.jsonl`
- **PhoneRef slice (4,949 rows):** `max_per_instruction=2` is strictly respected (4,357 unique raw instructions appearing once, 296 appearing twice, **0** appearing >2 times; normalized: 4,353 once, 298 twice, **0** >2). **3** byte-identical PhoneRef row pairs exist (indices `[306, 752]`, `[2471, 5354]`, `[4181, 4275]` — short `settings_toggle` tasks that happened to share both instruction and initial Home screen clock time). Benign.
- **Glaive slice (800 rows):** **4** byte-identical row pairs (`[2641, 3178]`, `[3004, 5653]`, `[3772, 5369]`, `[5101, 5426]`). Also note: 103/200 `no_call` Glaive rows are variations of `"Can you (please) order a pizza for me?"` (56 + 45 + 2 — standard artifact of `glaive-function-calling-v2`'s dominant refusal template, carried over from v2's `glaive-slice` sampler). Minor observation, non-blocking.

### 1.4 Train ↔ Eval Leakage
- **0** `task_id` overlap (`gen/train_sft.reworded.jsonl` vs `gen/eval_sft.jsonl`).
- **0** raw or normalized instruction overlap (`halo/train-mix.jsonl` vs `halo/eval.jsonl`).
- 167 PhoneRef train rows share an 8-gram template stem with eval (e.g., `"My inbox has an outdated meeting email and a newer rescheduled one for ..."`), always with distinct synthetic entities/names/numbers (same parametric template structure as v2).

### 1.5 Benchmark Contamination
- **`IOSWORLD_APPS` (26 apps in `phoneref/iosworld_adapter.py`):**
  - **650 new v3 rows:** **0 / 650** hits in `instruction`, `done` summary, or `metadata`.
  - **22 custom third-party iOSWorld apps:** **0** hits anywhere in `train-mix.jsonl` or `eval.jsonl`.
  - **4,468 v2-stream rows:** only pre-existing stock iOS apps (`notes`: 259, `weather`: 53, `mail`: 29 in instructions; `clock` = 0, held out for eval).
  - **800 Glaive rows:** 15 incidental English word hits (`weather`: 11, `notes`: 4), **0** PhoneRef tool-name collisions.
- **`data/real_ios/traces/*.jsonl` (30 unique prompts):**
  - **2** exact normalized matches (`"Turn on Silent Mode."` at `train-mix` rows 4914 & 4968 — generic v2 `settings_toggle` prompt). **0** overlaps with any new v3 category prompt.
- **`glaive-slice.manifest.json`:** Pin-locked against `BFCL@61fc0608` (all 11 categories) and `IFEval@966cd895` with 8-gram + exact + shared-function-name decontamination (dropped 37,910 shared-function-name, 1,514 8-gram, 25 exact, 1,079 parse, 47 too-long out of 112,960 rows; final quotas 480 call / 200 no_call / 120 chat = 800 rows).

---

## Check 2: Independent Recomputation of v2-Bug Fixes (Hard Invariants)

Independently parsed every snapshot and tool call across `data/sft-v3/halo/train-mix.jsonl` (4,949 PhoneRef rows, **7,699** `type` calls) and `data/sft-v3/halo/eval.jsonl` (200 PhoneRef rows, **371** `type` calls) without importing `scripts/sft_data_stats.py`.

### 2.1 `(clear, submit)` Quadrants
| Quadrant | `halo/train-mix.jsonl` | Share | `halo/eval.jsonl` | Share |
|---|---:|---:|---:|---:|
| `clear=False, submit=False` | 5,063 | 65.76% | 139 | 37.47% |
| `clear=False, submit=True` | 1,598 | 20.76% | 42 | 11.32% |
| `clear=True, submit=False` | 976 | 12.68% | 190 | 51.21% |
| `clear=True, submit=True` | 62 | 0.81% | 0 | 0.00% |
| **Total `clear=True`** | **1,038** | **13.48%** | **190** | **51.21%** |
| **Total `submit=True`** | **1,660** | **21.56%** | **42** | **11.32%** |

*(Exact match to reported stats; eval has higher `clear=True` share because held-out Clock Alarm/Timer fields are pre-filled with defaults like `"07:00"`, `"Alarm"`, `"3"`, `"Timer"`.)*

### 2.2 Invariant A — Zero Non-Input `type` Calls: **PASS**
- `train-mix.jsonl` target AX roles across all 7,699 `type` calls: `TextField`: **4,894**, `TextView`: **1,408**, `SearchField`: **1,397**.
- `eval.jsonl` target AX roles across all 371 `type` calls: `TextField`: **285**, `TextView`: **48**, `SearchField`: **38**.
- Non-input targets (`Button`, `PickerWheel`, `Icon`, etc.): **0**. `MISSING_REF`: **0**.

### 2.3 Invariant B — No `clear=True` on Empty/Placeholder Fields: **PASS**
- Across all **1,038** `clear=True` calls in `train-mix` and **190** in `eval`: **0** fire on an empty field or placeholder (`""`, `"Search"`, `"Search Maps"`, `"Search for a city or airport"`, `"Add note"`, `"App Library"`, or `val == label`). Every single `clear=True` replaces real pre-filled text (Calendar `Date`/`Starts`/`Ends`, Contacts Edit fields, Reminder rename titles, dirty re-search queries, Clock defaults).
- Reverse check (`clear=False` on non-empty/non-placeholder): **0** outside the **98** `mail_reply` `Message Body` rows (2 in eval), where `val="\n\nOn ..."` is the quoted email thread and `clear=False` intentionally preserves the quoted thread while inserting the reply at the cursor.

### 2.4 Invariant C — 100% `submit=True` on Search Fields: **PASS**
- `train-mix.jsonl`: **1,660 / 1,660 (100.00%)** of search-field `type` calls (`1,397` `SearchField` + `263` Spotlight `TextField "Search"`) set `submit=True`.
- `eval.jsonl`: **42 / 42 (100.00%)** (`38` `SearchField` + `4` Spotlight `TextField "Search"`) set `submit=True`.
- Non-search fields accidentally setting `submit=True`: **0** in train-mix, **0** in eval.

### 2.5 Invariant D — `tap → type` Coverage: **PASS**
- `train-mix.jsonl`: **7,601 / 7,699 (98.73%)** of `type` calls are immediately preceded by `tap` on the exact same `ref`.
- All **98 / 98** exceptions (1.27%) are exclusively `Mail` `@e5 TextField "Message Body"` in `mail_reply` (after tapping `Reply`, where real iOS auto-focuses above the quoted thread and tapping center puts the cursor inside quoted text).
- `eval.jsonl`: **369 / 371 (99.46%)**; both **2 / 2** exceptions are the exact same `Mail` `Message Body` reply case.

### 2.6 Invariant E — `done` Verification & Honest Give-Ups: **PASS**
- `train-mix.jsonl` tool immediately before `done`: `snapshot`: **3,301 (66.70%)**, `tap`: 931, `ask_user`: 430, `type`: 163, `swipe`: 124.
- Category cross-check on all 5,118 generated rows confirms **100%** of executed mutations call `snapshot` immediately before `done`, and **0** read-only, user-cancelled, or give-up rows emit spurious verification snapshots.
- **Honest give-ups (`train-mix.jsonl`):** **163 / 163 (100.00%)** checked Page 2 (`Page 2 of 2` observed in 163/163), searched in Spotlight or App Library, and observed `"No Results"` before calling `done` (**0** failures). Route diversity:
  - Page 2 → App Library search (`No Results`): **59**
  - Page 2 → App Library → Home → Spotlight (`No Results`): **55**
  - Page 2 → Spotlight (`No Results`): **49**

---

## Check 3: Qualitative Trajectory Inspection (Sampled Real Rows)

### 3.1 New Categories (12+ Full Trajectories Sampled Across All Sub-Routes)
Inspected full trajectories across all 4 new categories (`honest_giveup_missing_app`, `app_discovery_open`, `reveal_input_and_edit`, `multipart_read_act_verify`) plus `mail_reply`:
- **`honest_giveup_missing_app`** (`train-04500-giveup-whatsapp`, `train-04560-giveup-uber`, `train-04620-giveup-notion`): Clean, realistic multi-surface searches (Page 2 → App Library search / Spotlight → `No Results` → honest `done` citing exact surfaces checked).
  - *Minor quirk:* After `swipe({"direction": "left"})` onto Page 2 (which already returns the Page 2 snapshot), trajectories emit an immediately redundant `snapshot({})` returning the identical screen (`[1] swipe("left") -> [2] snapshot()`). Harmless (adds 1 step), non-blocking.
- **`app_discovery_open`** (`train-04680-discover-settings_toggle`, `train-04740-discover-contact_create`, `train-04800-discover-contact_create`, `train-04685-discover-reminder_create`, `train-04681-discover-reminder_complete`): Page 2 and Spotlight routes are clean, never cheat with `open_app`, complete the inner task accurately, verify with `snapshot()`, and give accurate `done` summaries.
  - *Minor quirk (App Library route, ~20% / ~36 rows):* In `train-04685-discover-reminder_create`, the target app `@e1 Icon "Reminders"` is placed on Page 2 (`home_page2_apps`), so `[1] swipe("left")` shows `@e1 Icon "Reminders"`, `[2] snapshot()` shows it again, and `[3] swipe("left")` ignores the visible icon to open it from App Library instead. Mildly suboptimal (non-blocking, since real users also swipe straight to App Library).
- **`reveal_input_and_edit`** (`train-04860-reveal-calendar-search`, `train-04913-reveal-calendar-research`, `train-04966-reveal-contact-edit`, `train-04861-reveal-reminder-rename`, `train-04871-reveal-contacts-research`): Excellent. Cleanly demonstrates tapping reveal buttons (`Search`, `Edit`), `clear=False, submit=True` on first search, `clear=True, submit=True` on re-search, `clear=True, submit=False` on pre-filled Contact/Reminder edits, and post-mutation `snapshot()` before `done`.
- **`multipart_read_act_verify`** (`train-05020-multipart-msg-to-contact`, `train-05063-multipart-msg-to-reminder`, `train-05106-multipart-event-to-message`): Clean end-to-end cross-app value transfer, explicit verification (e.g., searching Contacts for the newly saved contact + final `snapshot()`), accurate summaries carrying the read values.
- **`mail_reply`** (`train-00021-mail-reply`): Clean; tapping `Reply` opens compose with auto-focused `Message Body` containing quoted thread, `type(clear=False, submit=False)` inserts reply without tapping center or wiping quoted thread, then `Send` → `snapshot()` → `done`.

### 3.2 Reused v2 GLM-5.4 Instructions & The 192 Unmatched Rows
- Sampled 5 reworded v2 rows (`train-00000`, `train-00878`, `train-01773`, `train-02667`, `train-03563`): natural phrasing, entities match trajectories, `0 / 5,118` rows have any mismatch between `row["instruction"]` and `messages[1]`'s `Task: ...` header.
- **Why 192 / 4,468 v2-stream rows did not match:** Expected — `apply_cached_rewording.py` matched against curated v2 `train-mix.jsonl` (4,252 PhoneRef rows / 4,234 keys), which had already dropped 216 duplicate-instruction rows during v2 `export-halo` (`max_per_instruction=2`). 24 of those 216 collided on `(screen, done_summary)` with surviving keys; the remaining 192 had unique initial screens and kept their diverse generator templates.
- **FINDING (Minor — 1/4,949 row corrupted by key collision in `scripts/apply_cached_rewording.py`):**
  - `scripts/apply_cached_rewording.py` keys on `(initial_screen, done_summary)` assuming all colliding keys are semantically identical. Auditing all 3,478 reworded rows and all 48 duplicate key groups revealed **1 real entity-swapping collision**:
    - `train-01838-retrieval` (`retrieval_answer_done`) collided with `train-01526-retrieval` (identical Home screen clock time + identical generic `done` summary `"The room is Room 3C."`).
    - Its prompt was overwritten from `"Which room is 'Planning Session 838' on 2026-12-03 in?"` to `"Which room is 'Planning Session 199' on 2026-12-05 in?"`, while its trajectory still opens `'Planning Session 838'`.
  - Also noted **1 pre-existing v2 GLM-5.4 typo** carried over (`train-03930-ext-email`: `elijah.petrova@external.example` → `elijah.petrova@external.example.com`).
  - Only 1 out of 4,949 PhoneRef rows (0.02%) is affected by the key collision (47/48 duplicate key groups were `settings_toggle` with identical target state), so this is non-blocking on its own, though trivially fixable by refusing to reuse ambiguous keys or including the original instruction/entity check.

### 3.3 Glaive Rows (`halo/train-mix.jsonl` vs `halo-qwen35/train-mix.jsonl`)
- **MAJOR FINDING (Qwen3.5 dataset only — `halo-qwen35/train-mix.jsonl`):**
  - Across all 499 normalized multi-turn Glaive rows in `halo-qwen35/train-mix.jsonl`, system prompts are preserved (`0` dropped), role alternation is valid (`0` malformed), and PhoneRef rows are untouched (`0` changed).
  - **HOWEVER**, `hf_halo_sft.py prep`'s `"drop turns before the last user query (keep system)"` rule **wipes out ALL tool calls in 173 / 480 (36.0%) of Glaive `call` rows** (dropping `halo-qwen35`'s Glaive tool-calling rows from **480 → 307**, turning 173 tool-calling examples into context-free pleasantries like `user: "Thank you, that's all I needed."` → `assistant: "You're welcome!"` or `user: "That's great! Can you also book a ticket for this movie for me?"` while still attaching the unused tool definitions!).
  - Furthermore, some surviving multi-turn `call` rows lose their earlier clarifying turn (e.g., row 31 starts abruptly with `'The username should be "JohnDoe"...'` without the earlier `"I want to create an account"` turn; row 85 starts with `'Sure, the initial loan amount is $200,000...'`).
  - **Inkling (`data/sft-v3/halo/train-mix.jsonl`) is NOT affected** — all 480/480 Glaive `call` rows retain their full multi-turn conversations and tool calls.
  - We will check `scripts/hf_halo_sft.py` in Check 4 to understand why this normalization exists (likely Qwen3.5's chat template multi-turn tool-call restriction) and whether it is a known pre-existing v2 tradeoff or fixable (e.g. keeping up to the last tool-calling turn, or sampling single-turn Glaive `call` rows).

---

## Check 4: Launcher, Recipe & HF Upload Audit (`git diff 28a869a..HEAD`)

### 4.1 `scripts/modal_halo.py` (Inkling-2-Mini on Modal H200)
- **Transfer mechanism:** Uses `image.add_local_dir(LOCAL_DATA, "/phoneref_data_v3")` (Modal 1.7.0 startup mount, `copy=False`), followed by `_with_src(image)` (`phoneref/`, `recipes/`, `scripts/`). Verified recursively on `modal_halo.image._deps()` under Modal 1.7.0 that all 4 mounts including `('data/sft-v3/halo', '/phoneref_data_v3')` are registered.
- **v2/v3 isolation & verification:**
  - Launch-time (`modal.is_local()`) and container-time (`_prepare_data`) both call `_verify_v3_dir()`, verifying `data_version == "v3"` and computing on-disk sha256 for every file listed in `manifest-v3.json`.
  - Caches to `/runs/data/v3-<manifest_sha16>/halo` and symlinks `<halo_root>/data/phoneref` to it, keeping v2 caches untouched.
  - `DATA_REPO == ""`, `DATA_SECRETS == []` (no HF secret required, no HF download, cannot silently pull `fb3407a9`).
  - Refuses `PHONEREF_DATA_REPO`, `PHONEREF_DATA_REV`, `PHONEREF_GLAIVE_N` under v3, and refuses mixing v2/v3 recipes (`phoneref-sft-500` is the sole shared smoke recipe, tagged `-v3data`).
- **End-to-end readiness:** **PASS** — `PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::{prep,smoke,train --recipe phoneref-sft-v3-mix}` will run cleanly without missing files or stale v2 data. *(Note: `PHONEREF_DATA_DIR` is passed as-is to `add_local_dir`, so run from repo root or pass an absolute path.)*

### 4.2 `scripts/hf_halo_sft.py` (Qwen3.5-4B on HF Jobs H200)
- **`cioran123` removal:** **PASS** — `LOCKED_NAMESPACES = {"cioran123"}` explicitly refuses `cioran123`; `HF_SFT_BUCKET` defaults to `Sberm/phoneref-qwen35-sft`. *(Unrelated old GRPO recipes `recipes/phoneref-grpo-scaffold.yaml` and `recipes/phoneref-offline-grpo-whitecircle.yaml` still reference `cioran123` for v2 warm-start — out of scope for SFT v3.)*
- **v3 staging & outputs:** `stage --data data/sft-v3/halo-qwen35 --data-version v3` stages to `hf://buckets/Sberm/phoneref-qwen35-sft/inputs-v3`; `launch v3-smoke` and `launch v3-full-mix` read `/bucket/inputs-v3`, write `/bucket/outputs/v3-{smoke,full-mix}`, run the in-job render gate against `jinja-templates/qwen3/qwen3.5-native.jinja`, and use a 210m timeout for `v3-full-mix` (scaled for +35% tokens).
- **Minor gaps noted:**
  1. `check_data_version()` (lines 277–291) checks `manifest-qwen35.json["files"][name]["source_sha256"] == manifest-v3.json["files"][name]["sha256"]`, but does **not** re-hash the actual on-disk `.jsonl` files in `halo-qwen35/` against `manifest-qwen35.json["files"][name]["sha256"]`. (This audit independently verified all 3 on-disk files match 100%.)
  2. `launch sanity` (line 322) is hardcoded to v2 (`RUN=full-mix`, `/bucket/inputs/run_sft.sh`). Non-blocking because `run_sft.sh` already runs `sanity_generate.py` automatically at the end of `v3-full-mix`.

### 4.3 Recipe Parity (`diff -u` v2 vs v3)
- **`recipes/phoneref-sft-v3-mix.yaml` vs `recipes/phoneref-sft-full-mix.yaml`:** **IDENTICAL** on every hyperparameter (`model_name_or_path`, LoRA targets, `packing: true`, `max_length: 8192`, batch/accum `1/8`, `lr: 1.0e-04`, cosine, `warmup_steps: 8`, `num_train_epochs: 1.0`, `seed: 42`, `data_seed: 42`, `save_steps: 50`, `eval_steps: 25`). Only comments and `output_dir` (`checkpoints/phoneref-sft-v3-mix`) differ.
- **`recipes/phoneref-qwen35-4b-sft-v3-mix.yaml` vs `recipes/phoneref-qwen35-4b-sft-full-mix.yaml`:** **IDENTICAL** on every hyperparameter. Only comments and `output_dir` (`checkpoints/phoneref-qwen35-4b-sft-v3-mix`) differ.
- Both 500-row smoke recipes (`phoneref-sft-500.yaml`, `phoneref-qwen35-4b-sft-500.yaml`) point to `data/phoneref/train-500.jsonl`.

### 4.4 HF Dataset Upload Readiness (`data/sft-v3/halo/`)
- **Total size:** **104 MB** (9 files: `train-mix.jsonl` 49 MB, `train.jsonl` 48 MB, `train-500.jsonl` 4.8 MB, `eval.jsonl` 2.0 MB, plus 5 JSON manifests totaling ~8 KB). `data/sft-v3/halo-qwen35/` is **56 MB** (6 files).
- Layout is clean and self-contained (zero raw scratch files, zero `.env`/tokens). Ready to upload directly to a new repo (e.g. `gshost1/phoneref-ios-sft-v3-halo-mix`) or a new commit on `gshost1/phoneref-ios-sft` (preserving `fb3407a9` for v2).

### 4.5 Unit Tests Verified (Read-Only, No Bytecode)
- `pytest -q -o cache_dir=/tmp/pytest_audit_cache tests/test_sft_v3_launchers.py tests/test_generator_v3.py tests/test_simulator_v3.py`: **49 passed in 3.14s**.

---

## Final Verdict: **`SHIP WITH MINOR NOTES`**

- **Inkling-2-Mini v3 (`data/sft-v3/halo/` + `scripts/modal_halo.py`):** **Ready to upload & train (`SHIP`).** Every hard v2-bug fix invariant passes 100% on independent recomputation, zero iOSWorld contamination, zero train↔eval leakage, zero schema errors, and Modal v3 launcher guards + image mounts are verified end-to-end.
- **Qwen3.5-4B v3 (`data/sft-v3/halo-qwen35/` + `scripts/hf_halo_sft.py`):** **Runnable as-is, with one notable caveat to decide before launch.**

### Concrete Findings (Prioritized)
1. **[Medium — Qwen3.5 only] 173 / 480 (36.0%) Glaive tool-calling rows lose ALL tool calls in `halo-qwen35/train-mix.jsonl`:** `scripts/hf_halo_sft.py:92-106` (`normalize_row`) drops everything before the last user turn to match Qwen3.5's `<think>` serve template. On multi-turn Glaive rows ending in `"Thank you, that's all I needed." -> "You're welcome!"`, this strips the tool call and leaves 173 pleasantry-only rows (with unused tool schemas attached), reducing Qwen3.5's Glaive `call` rows from 480 → **307** (and stripping setup context from some surviving multi-turn rows like rows 31 & 85). *Inkling `halo/train-mix.jsonl` is unaffected (480/480 intact).* Consider keeping up to the last tool-calling turn (or sampling single-turn Glaive `call` rows) if maximizing Qwen3.5 BFCL retention matters; otherwise safe to ship as-is (still > v2's normalized count, 0 render failures).
2. **[Minor — 1 row / 0.02%] Rewording key collision in `scripts/apply_cached_rewording.py`:** `train-01838-retrieval` (`retrieval_answer_done`) collided on `(initial_screen, "The room is Room 3C.")` with `train-01526-retrieval`, overwriting its prompt from `'Planning Session 838' (2026-12-03)` to `'Planning Session 199' (2026-12-05)` while the trajectory still taps `Planning Session 838`. (Plus 1 pre-existing v2 GLM-5.4 typo: `train-03930-ext-email` `.example` → `.example.com`.)
3. **[Minor — Launcher hardening] `scripts/hf_halo_sft.py:277-291` (`check_data_version`)** checks `manifest-qwen35.json` `source_sha256` against `manifest-v3.json`, but doesn't hash the on-disk `.jsonl` files in `halo-qwen35/` (verified clean by this audit). `launch sanity` (line 322) is hardcoded to v2 `full-mix`.
4. **[Minor — Trajectory polish]** `honest_giveup_missing_app` and `app_discovery_open` emit a redundant `snapshot({})` right after `swipe("left")` onto Page 2, and the ~20% App Library discovery route (`train-04685-discover-reminder_create`) swipes past the target icon already visible on Page 2.
5. **[Minor — Pre-existing Glaive v2 artifact]** 103/200 Glaive `no_call` rows are `"Can you (please) order a pizza for me?"` and `train-mix.jsonl` has 7 byte-identical row pairs (3 PhoneRef `settings_toggle` pairs under `max_per_instruction=2`, 4 Glaive pairs).

### Proof Commands Run
- Manifests & schema validation: `PYTHONPATH=. /home/george/Projects/halo-hackathon/.venv/bin/python` (sha256 + JSON/role/tool-arg audit across all 7 JSONL files -> 0 errors).
- Leakage & contamination: `PYTHONPATH=. /home/george/Projects/halo-hackathon/.venv/bin/python` (0 task_id/instruction eval leaks; 0/650 `IOSWORLD_APPS` hits in new v3 rows; 2 generic `"Turn on Silent Mode."` matches with `data/real_ios/traces/`).
- Independent invariant recomputation: `PYTHONPATH=. /home/george/Projects/halo-hackathon/.venv/bin/python` (7,699 train-mix / 371 eval `type` calls: 0 non-input, 0 bad clears, 1,660/1,660 search submits, 98.73% tap→type with 98/98 `mail_reply` exceptions, 100% post-mutation verify, 163/163 verified honest give-ups).
- Recipe parity & `cioran123` scan: `diff -u recipes/phoneref-sft-{full,v3}-mix.yaml`, `diff -u recipes/phoneref-qwen35-4b-sft-{full,v3}-mix.yaml`, `rg -n "cioran123" scripts/ recipes/`.
- Modal 1.7.0 & HF launcher local checks: `PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo /home/george/.local/share/uv/tools/modal/bin/python` (verified `DATA_SECRETS=[]`, all 4 mount layers including `/phoneref_data_v3`) + `hf_halo_sft.check_data_version(Path("data/sft-v3/halo-qwen35"), "v3")`.
- V3 unit tests: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/george/Projects/halo-hackathon/.venv/bin/pytest -q -o cache_dir=/tmp/pytest_audit_cache tests/test_sft_v3_launchers.py tests/test_generator_v3.py tests/test_simulator_v3.py` -> `49 passed in 3.14s`.
