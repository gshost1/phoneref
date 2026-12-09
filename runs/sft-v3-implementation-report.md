# SFT v3 Implementation Report (Phase A — local, $0)

**Started:** 2026-12-09 · **Machine:** laptop (keysrs-server) · **Branch:** `feat/sft-v3-data-fix` · **Agent:** Claude Opus 5.5 (single session, no sub-agents)
**Plan:** `runs/sft-v3-data-fix-plan.md` · **Spend:** $0 (no Modal/HF Jobs/OpenRouter calls)

## Progress log
- [x] Step 1: simulator (Mail search placeholder, Home Page 2 / App Library, Spotlight app search, pre-filled edit / re-search states)
- [ ] Step 2: generator (`tap→type`, smart `clear`, `submit` on search, verify `snapshot` before `done`, 4 new categories)
- [ ] Step 3: unit tests + full pytest
- [ ] Step 4: local v3 export, stats audit, render check
- [ ] Step 5: training script prep (modal_halo.py, hf_halo_sft.py, v3 recipes)


## Step 1 — Simulator (`phoneref/sim/simulator.py`, `phoneref/sim/state.py`, `phoneref/tasks.py`)
- **Focus tracking:** a tapped/typed input records `params["_focus"]`; `iPhoneSimulator.is_focused(ref)` tells the generator whether a field already holds the keyboard. Screens that open with the keyboard up set focus on their one field (Spotlight `TextField "Search"`, Calendar search, Phone search tab, Notes "New Folder" name, Reminders item title, and Mail Reply/Forward `Message Body`, which now also shows the keyboard like a real phone). Swipes, non-input taps, Search/Return (`submit`) and leaving an app drop focus.
- **Placeholders:** `is_placeholder_value(label, value)` (empty, value == label, or `search` / `search maps` / `search for a city or airport` / `add note` / `app library`). Mail's `SearchField` keeps reporting `val="Search"` while empty (real iOS AX), but the generator now treats it as empty. The sim already kept the real query in `params["query"]`, so typing into the placeholder without `clear` gives exactly the typed query; typing into a real query without `clear` appends (dirty re-search state), with `clear` replaces — both covered by tests.
- **Home Screen page 2 + App Library:** `swipe("left")` on Home pushes `home_page2` ("Page 2 of 2", 14 stock filler apps), again pushes `app_library` (7 category folders + `SearchField "App Library"` with prefix search / "No Results"); `swipe("right")` goes back. New `PhoneState.home_page2_apps` (layout only, not graded, round-trips through task JSON) moves stock apps off page 1 to the front of page 2.
- **Spotlight app search:** every installed app (page 1, dock, page 2) is searchable as the Top Hit; uninstalled apps (Spotify, Slack, Notion, Venmo, Uber, WhatsApp, Discord, Strava, Duolingo, Instagram) show `No Results` (kept the existing capitalised `No Results` string the sim and real iOS already use).
- **Pre-filled edit / re-search states:** Contacts Edit form (pre-filled First/Last/Company/Phone/Email) and search fields holding a typed query are the dirty states `reveal_input_and_edit` uses; no new screen needed.
- **Tests:** new `tests/test_simulator_v3.py` (12 tests). Full suite: `776 passed, 15 skipped in 52.09s` (baseline before edits: `764 passed, 15 skipped`).
