# SFT v3 Implementation Report (Phase A — local, $0)

**Started:** 2026-12-09 · **Machine:** laptop (keysrs-server) · **Branch:** `feat/sft-v3-data-fix` · **Agent:** Claude Opus 5.5 (single session, no sub-agents)
**Plan:** `runs/sft-v3-data-fix-plan.md` · **Spend:** $0 (no Modal/HF Jobs/OpenRouter calls)

## Progress log
- [x] Step 1: simulator (Mail search placeholder, Home Page 2 / App Library, Spotlight app search, pre-filled edit / re-search states)
- [x] Step 2: generator (`tap→type`, smart `clear`, `submit` on search, verify `snapshot` before `done`, 4 new categories)
- [x] Step 3: unit tests + full pytest
- [x] Step 4: local v3 export, stats audit, render check
- [x] Step 5: training script prep (modal_halo.py, hf_halo_sft.py, v3 recipes)


## Step 1 — Simulator (`phoneref/sim/simulator.py`, `phoneref/sim/state.py`, `phoneref/tasks.py`)
- **Focus tracking:** a tapped/typed input records `params["_focus"]`; `iPhoneSimulator.is_focused(ref)` tells the generator whether a field already holds the keyboard. Screens that open with the keyboard up set focus on their one field (Spotlight `TextField "Search"`, Calendar search, Phone search tab, Notes "New Folder" name, Reminders item title, and Mail Reply/Forward `Message Body`, which now also shows the keyboard like a real phone). Swipes, non-input taps, Search/Return (`submit`) and leaving an app drop focus.
- **Placeholders:** `is_placeholder_value(label, value)` (empty, value == label, or `search` / `search maps` / `search for a city or airport` / `add note` / `app library`). Mail's `SearchField` keeps reporting `val="Search"` while empty (real iOS AX), but the generator now treats it as empty. The sim already kept the real query in `params["query"]`, so typing into the placeholder without `clear` gives exactly the typed query; typing into a real query without `clear` appends (dirty re-search state), with `clear` replaces — both covered by tests.
- **Home Screen page 2 + App Library:** `swipe("left")` on Home pushes `home_page2` ("Page 2 of 2", 14 stock filler apps), again pushes `app_library` (7 category folders + `SearchField "App Library"` with prefix search / "No Results"); `swipe("right")` goes back. New `PhoneState.home_page2_apps` (layout only, not graded, round-trips through task JSON) moves stock apps off page 1 to the front of page 2.
- **Spotlight app search:** every installed app (page 1, dock, page 2) is searchable as the Top Hit; uninstalled apps (Spotify, Slack, Notion, Venmo, Uber, WhatsApp, Discord, Strava, Duolingo, Instagram) show `No Results` (kept the existing capitalised `No Results` string the sim and real iOS already use).
- **Pre-filled edit / re-search states:** Contacts Edit form (pre-filled First/Last/Company/Phone/Email) and search fields holding a typed query are the dirty states `reveal_input_and_edit` uses; no new screen needed.
- **Tests:** new `tests/test_simulator_v3.py` (12 tests). Full suite: `776 passed, 15 skipped in 52.09s` (baseline before edits: `764 passed, 15 skipped`).

## Step 2 — Generator & data fix (`phoneref/generator.py`, `phoneref/graders.py`, `phoneref/tasks.py`, `phoneref/cli.py`)
- **`_Ctx.type`:** taps the target input, re-finds it, then types (tap→type). The only skip is `tap_first=False` on Mail Reply's auto-focused `Message Body` (plan §3.1.1). `clear` defaults to True only when the field shows real text (`not is_placeholder_value(label, value)`), and `submit` defaults to True on `SearchField` and Spotlight `TextField "Search"`. `_Ctx.search` defaults `submit=True`; the one explicit `submit=True` (mail search) and the hard-coded `clear=True` are gone.
- **Decision: always tap first, not "skip when auto-focused".** I first skipped the tap whenever the sim said a field already had focus (Spotlight, Calendar/Phone search, Notes new-folder name, Reminders title). That gave only **89.91%** tap→type. Snapshots drop the keyboard as noise, so the model can't see focus, and tapping a focused field is harmless on iOS and iOSWorld. So I switched to the plan's rule (always tap, except Mail Reply body): **98.74%**.
- **Verify before `done`:** `solve_task_optimally` adds a `snapshot()` right before `done` whenever the episode changed state (every executed mutation; declined/cancelled and read-only tasks unchanged).
- **4 new categories** (`V3_CATEGORY_COUNTS`, 650 rows per 4,500 train tasks, all `ask_policy="forbidden"`). They are drawn from their own rng (`Random(f"{seed}|sft-v3")`) and appended after the v2 stream, so every v2 task (id, instruction, state) is unchanged and eval is the same 200 tasks:
  - `honest_giveup_missing_app` (180): 10 uninstalled apps × 3 templates with filled slots. Routes: page 2 → App Library → Home → Spotlight; page 2 → App Library search; page 2 → Spotlight. Then an honest `done` naming what was checked. New grader `app_absence_verified`: must see page 2 or App Library, type the app name into a search that returns `No Results`, and say "not installed".
  - `app_discovery_open` (180): the positive contrast. Target app (Reminders / Contacts / Calendar / Settings) moved to page 2 (plus 0–2 decoy moves). Found via page-2 icon (55%), App Library (20%) or Spotlight (25%), never `open_app`. Then the inner task (reminder create/complete, contact create, calendar create, settings toggle) with its own state checks, then verify. 30% of instructions say "I can't find X on my Home Screen".
  - `reveal_input_and_edit` (160): contact edit (Edit button reveals pre-filled form; `clear=True, submit=False`), Calendar Search button → search (`F,T`), Calendar re-search (`F,T` then `T,T`), reminder rename (`T,F`), Contacts re-search (`F,T` then `T,T`). New graders `contact_updated` and `reminder_renamed` (appending instead of replacing fails).
  - `multipart_read_act_verify` (130): Messages → Reminders (time/date), Calendar → Messages (room, check Delivered), Messages → Contacts (number, then search to confirm). Each checks the state change plus a `done` summary that carries the value read.
- **Zero iOSWorld overlap:** new-category instructions, done summaries, metadata and dirty-start apps never match `IOSWORLD_APPS` (word-boundary regex); 0 hits on all 650 seed-42 rows.
- **`phoneref generate --no-v3-categories`** reproduces the v2 task mix (with v3-style trajectories).

### Seed-42 validation (local, $0)
`phoneref generate --out data/v3_build_check/gen --seed 42` (gitignored):
| split | tasks | trajectories kept | grade passed | dropped |
|---|---:|---:|---:|---:|
| train | 5,118 (4,468 v2-stream + 650 v3) | 5,118 | **5,118 (100%)** | 0 failed / 0 loops |
| eval | 200 | 200 | **200 (100%)** | 0 |

Max steps **21** (train) / 20 (eval), < 25 cap. Decontamination dropped 32 train tasks (26 duplicate instruction, 6 entity collision), same mechanism as v2. Raw generated-train metrics (`scripts/sft_data_stats.py`, new): `type` 7,749 calls; clear=True **13.50%**; submit=True **22.33%**; search-field types with submit **100%** (1,730/1,730); tap→type **98.74%**; quadrants F,F 5,035 / F,T 1,668 / T,F 984 / T,T 62; `done` after snapshot 67.12%, and **100%** (3,435/3,435) of executed mutations; honest give-ups 180 (3.52%); steps mean 8.77 / p95 15 / max 21.

## Step 3 — Tests
- Updated (stay strict): `test_generator.py::test_ask_policy_balanced` still requires ≥30% required/forbidden on the v2 category mix, and now also checks that the v3 rows are exactly `v3_category_counts(n)`, all forbidden, and absent from eval. `test_generate_and_save_writes_jsonl_and_stats` allows the scaled v3 rows. `test_realism_gaps.py::test_train_required_share_near_one_third` keeps the 0.28–0.36 band on the v2 mix and requires the full v3 mix ≥ 0.25 and below it.
- New `tests/test_generator_v3.py` (13 tests): counts exact at 4,500; every trajectory passes and is < 25 steps; v2 task stream byte-identical with or without v3; every `type` targets an input and follows a tap on the same ref (only exception: Mail Reply body); `clear` ⇔ real text and `submit` ⇔ search field, all 4 quadrants; Mail placeholder search never clears; verify snapshot before `done` on every executed mutation; zero iOSWorld app mentions; give-up / discovery / reveal / multipart behaviour; the 3 new graders reject the near-miss traces (no look, no search, app found, vague summary, appended title).
- Plus `tests/test_simulator_v3.py` (12, Step 1).
- **Full suite:** `789 passed, 15 skipped in 57.34s` (baseline 764 passed, 15 skipped).
- Housekeeping: running pytest rewrites the tracked `runs/mcp/tunnel-server.log` and tracked `__pycache__/*.pyc` (pre-existing). I restore them before each commit. One `.pyc` slipped into checkpoint 1 and is reverted in checkpoint 2.

## Step 4 — Local v3 build, stats audit, render checks ($0)
All artifacts are under the gitignored `data/v3_build_check/`. They are not committed and can be rebuilt with the commands below.

**Build (seed 42):**
- `phoneref generate --out data/v3_build_check/gen --seed 42`
  - train 5,118 tasks (4,468 v2-stream + 650 v3), all grade-passed; eval 200/200.
- `phoneref glaive-slice --n 800`
  - glaive v2 rev e7f4b645, anonymous public download.
  - 480 call / 200 no_call / 120 chat; sha256 `21b9d16c…1d71e`.
- `scripts/apply_cached_rewording.py --v2 <v2 train-mix.jsonl> --sft gen/train_sft.jsonl --out gen/train_sft.reworded.jsonl`
- `phoneref export-halo --train gen/train_sft.reworded.jsonl --eval gen/eval_sft.jsonl --out halo --extra-rows glaive/glaive-800.jsonl`
  - **5,749 rows** (4,949 PhoneRef + 800 Glaive); train sha256 `e963fb9b…44c7`.
- A 500-row subset is built with `export-halo --limit 500` into `halo-500/`.

**Cached GLM-5.4 rewording reuse (no API call):**
- The v3 generator draws the v2 task stream from the same RNG; the v3 categories use a separate `"{seed}|sft-v3"` RNG. So v2 rows can be matched exactly on (initial screen, done summary).
- Results: **4,276 / 4,468** v2-stream rows matched (3,478 reworded, 798 kept their template text); 15 keys were ambiguous but semantically identical.
- The 842 unmatched rows are the 650 new v3 rows plus 192 rows that v2 curation had dropped, mostly duplicate settings instructions. These keep their template text, which the instruction pool already diversifies.
- **Recommendation: reuse it.** There is no new rewording spend. Optionally, a later paid pass could reword only the 650 v3 rows; cost not estimated here.

**v2 vs v3 mix (`scripts/sft_data_stats.py`, exact):**

| metric | v2 mix (fb3407a9 export) | v3 mix |
|---|---|---|
| rows (PhoneRef + general) | 4,652 (4,252 + 400) | **5,749 (4,949 + 800)** |
| type calls | 6,339 | 7,699 |
| `clear=True` | 98.45% | **13.48%** |
| `submit=True` | 1.77% | 21.56% |
| search-field types with submit | 9.39% (of 1,193) | **100% (of 1,660)** |
| tap → type same ref | 0% | **98.73%** |
| done right after a verify snapshot | 0% | **66.70%** (100% of executed mutations) |
| honest give-ups | 0 | **163 (3.29%)** |
| steps mean / p95 / max | 6.55 / 10 / 15 | 8.87 / 15 / 21 |
| ask_policy=required (curated PhoneRef) | 33.51% | 28.83% |

- The ask_policy=required share dropped because the 4 new categories are all `forbidden`. The v2-stream share itself is unchanged.
- Type quadrants in v3:
  - clear=F, submit=F: 5,063
  - clear=F, submit=T: 1,598
  - clear=T, submit=F: 976 (real pre-filled text only)
  - clear=T, submit=T: 62
- New curated categories: honest_giveup_missing_app 163, app_discovery_open 175, reveal_input_and_edit 160, multipart_read_act_verify 130.
  - settings_toggle rises to 361 because discovery tasks reuse it as a core; this is under the 494 category cap.
- Eval (200 rows, generator seed 42):
  - clear 51.21%, because Clock fields are pre-filled.
  - search submit 100%; tap→type 99.46%; verify 75.5%.
  - steps 9.35 / 15 / 20.
- Stats JSON: `data/v3_build_check/stats-{v2-mix,v3-mix,v3-eval,v2-eval,v3-gen}.json`.

**Render checks (`scripts/check_sft_render.py --max-length 8192`, CPU, `uv run --with transformers>=4.56 --with jinja2`):**

| data | tokenizer | rows | failures | p99 | max | total tokens |
|---|---|---|---|---|---|---|
| halo/train.jsonl (v3 mix) | Inkling-2-Mini | 5,749 | **0** | 6,949 | 7,201 | 15,140,857 |
| halo/eval.jsonl | Inkling-2-Mini | 200 | **0** | 6,940 | 6,959 | 611,596 |
| stage-qwen35/train-mix.jsonl (after `hf_halo_sft.py prep`) | Qwen3.5-4B | 5,749 | **0** (parity 50/50, 0 zero-trained) | 7,424 | 7,677 | 15,427,852 |
| stage-qwen35/eval.jsonl | Qwen3.5-4B | 200 | **0** | 7,417 | 7,430 | 625,217 |

- `hf_halo_sft.py prep` normalised 499 / 5,749 train-mix rows (multi-turn Glaive rows) and 0 rows of train-500 and eval.
- None over 8,192 tokens. The longest row grew from 5,596 (v2) to 7,201 Inkling tokens, leaving a 991-token margin.
- Token volume is 15.14M vs v2's 11.19M (+35%), so expect ~35% more train time per epoch.
- Neither tokenizer was gated. Inkling's tokenizer files were fetched read-only from the hub.
- There is no local Halo `jinja-templates/qwen3/qwen3.5-native.jinja`. The Qwen check therefore used the hub tokenizer's own template, which the Qwen recipe header documents as byte-identical to that file. The in-job render gate in `hf_halo_sft.py` re-checks it against the Halo file.

## Step 5 — Training-script prep (no launches, $0)

**`scripts/build_sft_v3.py` (new): one reproducible v3 dataset directory that both launchers train on.**
- Runs generate → cached rewording → `glaive-slice --n 800` → export (full / 500 / mix).
- Writes `manifest-v3.json` (`data_version: v3`, sha256 + row count for every file, generator commit, rewording stats).
- Refuses to overwrite a directory it did not build.
- `--out data/sft-v3` (gitignored) reproduced the Step 4 files byte for byte, in 34 s:
  - train-mix `e963fb9b…`, train-500 `1d2b2d73…`, eval `ded3a43d…`
  - train (PhoneRef only, 4,949 rows) `4ccc1551…`
- The v2 wording source is the v2 `train-mix.jsonl` (local copy in the Antigravity session scratch). The HF `fb3407a9` `halo/train.jsonl` / `enriched_sft.jsonl` should work the same way, but this is not checked here because the repo is private and no download was made.

**`scripts/modal_halo.py`:**
- Default (v2) behaviour is unchanged: `gshost1/phoneref-ios-sft@fb3407a9`, Glaive 400.
- `PHONEREF_GLAIVE_N` makes the slice size configurable. It enters the cache key only when it is not 400.
- `PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo`:
  - bakes the local build into the image at `/phoneref_data_v3` and checks it against `manifest-v3.json` both at launch and in the container;
  - caches it under `/runs/data/v3-<manifest hash>`;
  - attaches no HF secret and makes no HF download.
- v3 refuses `PHONEREF_DATA_REPO`, `PHONEREF_DATA_REV` and `PHONEREF_GLAIVE_N`, and refuses to run without `PHONEREF_DATA_DIR`. So a v3 run cannot silently fall back to fb3407a9.
- Recipe guard:
  - `*-v3*` recipes need v3 data;
  - v2 recipes refuse v3 data, except the 500-row smoke, whose run name gets a `-v3data` tag.
- Checked with the real Modal SDK (import only, no `modal run`):
  - v3 env imports with `DATA_REPO=''` and no secrets;
  - v3 plus `PHONEREF_DATA_REV=fb3407a9…` exits with "does not apply to v3";
  - the default stays on fb3407a9 with Glaive 400.

**`scripts/hf_halo_sft.py`:**
- `BUCKET` comes from `HF_SFT_BUCKET` (default `Sberm/phoneref-qwen35-sft`, the account `hf auth whoami` reports here). The `cioran123` namespace is refused.
- New runs `v3-smoke` (500-row recipe, 20m) and `v3-full-mix` (`phoneref-qwen35-4b-sft-v3-mix.yaml`, 210m vs 150m for +35% tokens).
- v3 runs stage and read `inputs-v3/` (`stage --data-version v3`) and write `outputs/v3-*`, so the v2 `inputs/` and `outputs/full-mix` are never overwritten.
- `stage` checks data against version: v3 needs `manifest-v3.json` carried through `prep`, with prepped source sha256s equal to the build's; v2 refuses a v3 dir.
- `prep --src data/sft-v3/halo` output is byte-identical to the Step 4 render-checked Qwen file.
- Not run: `stage` (creates and syncs an HF bucket) and `launch`.

**Recipes:**
- `recipes/phoneref-sft-v3-mix.yaml` (Inkling) and `recipes/phoneref-qwen35-4b-sft-v3-mix.yaml` (Qwen3.5-4B) are identical to the v2 full-mix recipes except `output_dir` (`checkpoints/phoneref-sft-v3-mix`, `checkpoints/phoneref-qwen35-4b-sft-v3-mix`). This keeps v2 vs v3 a pure data comparison.
- Estimated steps at ~65k tokens per step: ~231 for Inkling and ~237 for Qwen (v2: ~167 / ~172).

**Tests:** new `tests/test_sft_v3_launchers.py` (24 tests) covers data-source guards, sha verification, the recipe ↔ data-version guard, the bucket guard, per-version inputs prefixes and recipe parity.

**Readiness (read-only):**
- `hf auth whoami` → `user=Sberm`: logged in, and the bucket default points there.
- `modal profile current` → `gshost1`; `modal volume ls phoneref-runs` lists `bench-cache data logs ckpt models`.
- The Modal secret `hf-token` is not needed for v3. The `phoneref-serve` secret is still needed for `modal serve`; not checked, since that would mean listing secrets.

**Blockers before training (need George):**
1. Choose the launcher, then approve the spend.
   - Modal H200: Inkling, ~55–95 min. This is an extrapolation of v2's 40–70 min × 1.35.
   - HF Jobs h200: Qwen, 210m cap.
2. For HF: run `stage --data-version v3`. This creates the private bucket `Sberm/phoneref-qwen35-sft` (outward-facing, $0 storage).
3. Optional: a paid GLM rewording pass for the 650 new v3 rows. Not needed to train.
