# SFT v3 Implementation Report (Phase A — local, $0)

**Started:** 2026-12-09 · **Machine:** laptop (keysrs-server) · **Branch:** `feat/sft-v3-data-fix` · **Agent:** Claude Opus 5.5 (single session, no sub-agents)
**Plan:** `runs/sft-v3-data-fix-plan.md` · **Spend:** $0 (no Modal/HF Jobs/OpenRouter calls)

## Progress log
- [x] Step 1: simulator (Mail search placeholder, Home Page 2 / App Library, Spotlight app search, pre-filled edit / re-search states)
- [x] Step 2: generator (`tap→type`, smart `clear`, `submit` on search, verify `snapshot` before `done`, 4 new categories)
- [x] Step 3: unit tests + full pytest
- [ ] Step 4: local v3 export, stats audit, render check
- [ ] Step 5: training script prep (modal_halo.py, hf_halo_sft.py, v3 recipes)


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
