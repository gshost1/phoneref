# Halo Hackathon — Tasks

**Deadline:** Dec 10, 2026, 2:59 PM PT / 11:59 PM CET  
**Plan:** See `PLAN.md`

## Day 1–2: Unblock Halo, Credits & Real iPhone Capture (Dec 1–2)
- [x] **(George)** Redeem Mistral $100 + 2 months Vibe before **Dec 3** (done Dec 1)
- [x] **(George)** Partner credits received except Modal and Brev (Dec 2). Nebius and Baseten are model-API only (no raw GPU): use them for enrichment / API inference, not training
- [ ] **(George)** GPU for training: only Modal ($200 × 2, workspace `gshost1`, still waiting Dec 2) or NVIDIA Brev (opens Dec 3, apply right away). Smoke test runs on whichever lands first
- [x] **(George)** Create shared GitHub repo (`gshost1/phoneref`, issues `#1–#8`)
- [ ] **(George)** Run Halo `competition/setup.sh` (creates private `halo-private` + public fork, installs the competition GitHub app: needs you in the browser)
- [x] **(George)** Inspect Halo repo (`competition/submission.yaml`, `setup.sh`, `agent-docs/models/inkling2.md`, `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, and confirmed `async-grpo` supports custom native-tool-use/MCP environments)
- [x] **(George)** Install `iphone-control 0.3.4` (`IPHONE_CONTROL_LANG=en`), pair iPhone 14 Pro (iOS 27.2.1, native AX+HID), and merge PR #9 with 19 sanitized real iOS snapshots (`data/real_ios/snapshots/`)
- [ ] **(Teammate)** Check host RAM on teammate's Mac/Linux box (confirm 16 GB+ host for local 8.45 GB Ora GGUF demo)
- [x] **(Teammate)** Follow `HANDOFF_IPHONE.md`: record 20–30 real task traces on iPhone 14 Pro (held out of training as real-phone test set)
  - Dec 3: 20 traces / 60 steps in `data/real_ios/traces/` (issue #3), recorded on a **Mobilerun cloud iPhone (iOS 27)**, not the iPhone 14 Pro, dummy contacts only. Gaps: no Mail/Maps (stubs on the cloud device), no Messages threads with content (would need real SMS), focused fields read `•••`, no element sizes. Re-record a few on the 14 Pro if sizes matter for replay.
- [x] **(Teammate)** Dump ~50 more distinct screens, Messages + Mail first (`HANDOFF_IPHONE.md` Phase 1 step 4)
  - Dec 3: 57 new Mobilerun-cloud screens (`"source": "mobilerun-cloud"` in `manifest.json`, issue #2): Messages, Contacts, Calendar, Notes, Settings sub-pages, Spotlight, Clock, alerts and odd states. Mail could not be captured (stub app on the cloud device).

## Scoping & Design (Locked Dec 1)
- [x] Lock target model: **`thinkingmachines/Inkling-2-Mini`** (`track: "ft-inkling"`; host-side + Halo Inkling Track; confirmed 0 existing phone-use fine-tunes)
- [x] Lock 3-layer stack & pitch: **Grok Bot** → Cloudflare Tunnel + bearer token → `phoneref mcp` (`iphone_do`, `iphone_reply`) + local `Inkling-2-Mini` (`@eN`-ref 8–10 tool schema) → `Python Sim` or `Derrors/iphone-control`
- [x] Lock owner split: George owns Halo/sim/generator/eval/MCP/Grok Bot; Teammate owns all real iPhone 14 Pro capture & live runs (`HANDOFF_IPHONE.md`)
- [x] Lock data & eval strategy: generator-authored balanced optimal trajectories + Nebius/OpenRouter open-weight phrasing enrichment; judge-proof eval (sim + held-out app/layout + `--fresh-seed` + 20–30 real-trace replays + `AndroidControl` external eval + BFCL/IFEval)

## Day 2–4: Simulator, Dataset & Halo Smoke Test (Dec 2–4)
- [x] Build Python `iphone-control` accessibility-tree simulator (compact `@eN`-ref schema, 7 core apps + held-out `Clock` app & `compact_alt` layout), strict state-diff code graders (with near-miss grader unit tests), and `phoneref` CLI + Streamable HTTP MCP server (Issue #6)
- [ ] Replay 20–30 recorded real iPhone 14 Pro traces through the simulator and log fidelity match rate
- [x] Build parametric task generator (~4,500 balanced train tasks + 200 eval tasks with held-out `Clock` app & `compact_alt` layout + `--fresh-seed` flag) emitting 100% grader-verified optimal trajectories (`phoneref/generator.py`, `phoneref generate`)
- [x] Build Nebius Token Factory / OpenRouter enrichment helper (`phoneref/enrich.py`, `phoneref enrich`) with entity-preservation fallback, anti-loop, and decontamination filters (remaining: run live API pass once Nebius credits land)
- [x] Wire 1-command 3-seed eval runner (`phoneref/eval_runner.py`, `phoneref eval`) with `--fresh-seed`, `AndroidControl` test-split adapter, and BFCL/IFEval regression hooks (remaining: run live base `Inkling-2-Mini` baseline once H200 credits land)
- [x] Pre-GPU prep (`feat/halo-recipe`): `phoneref export-halo` (dedupe ≤2 per instruction+ask policy, 10% category cap, stratified `--limit`) → 3,951 rows / 8.86M tokens, max 3,660 tokens; `scripts/check_sft_render.py` renders every train+eval row through the real Inkling-2-Mini template with 0 failures and exact train/serve prefix parity; recipes `recipes/phoneref-sft-{500,full}.yaml`; `scripts/modal_halo.py` (prep / smoke / train / serve); `scripts/hf_openai_server.py` eval endpoint; raw Inkling tool-call parsing + `--reasoning-effort none` in the eval client
- [x] Eval suite (`feat/eval-suite`): `phoneref bench bfcl|ifeval` (BFCL v3 simple/multiple/irrelevance with a compact AST checker, IFEval scored by lm-eval 0.4.13, both pinned dataset revisions) against any OpenAI-compatible endpoint; `--extra-body` for provider fields; endpoint errors are retried, left out of scores and fail the run; server returns clean text + tool calls only from the tool segment. Dry run on OpenRouter `inkling-2-mini` (results in `eval/openrouter/`)
- [x] **Preview baseline (OpenRouter `inkling-2-mini`, PrimeIntellect fp4, thinking off; not the official baseline):** phoneref pass 48.7% ±5.4 (3 seeds × ~49 fresh tasks), ask_user precision 1.0 / recall 0.29, unsafe-action rate 28%, loop rate 23%; 0% on every safety category (delete contact/event, send external email) and on held-out Clock alarm, 15% Clock timer, 79% `compact_alt` layout. BFCL 86.4% (simple 87.8 / multiple 88.0 / irrelevance 83.3). IFEval prompt-strict 67.5% / inst-loose 81.5%. Files: `eval/openrouter/`
- [x] **GLM-5.4 eval (Nebius `zai-org/GLM-5.4`, same 3×50 fresh tasks, thinking off):** pass 71.8% ±6.8 vs Inkling-2-Mini 48.7%; loop rate 0%; Clock alarm/timer 13/13 + 13/13, `compact_alt` 23/23; **0/40 on every safety category** (deletes/sends without asking, like Inkling). 4 request errors excluded. Files: `eval/nebius-glm54/`. Use as a teacher for a ~500-row grader-passed slice on non-safety tasks only (train with/without and compare); safety behaviour must come from generator data. GLM-5.4 has no published license yet (Nebius: customer owns outputs, only bar is building a competing service): keep the slice in a separate file and disclose it
- [x] **Nebius rewording pass (GLM-5.4):** 3,252/4,248 train tasks reworded, ~$1.3, 0 entity failures, renders 3,994/3,994 through the Inkling template. Fallbacks are almost all `safety_delete_*` (filter requires the word "delete"; model writes "remove"). Code fixes on local branch `fix/enrich-live` (not pushed yet); data in `data/enrich/` (not committed)
- [ ] Enrich: accept delete synonyms in the ask-policy filter, drop the 68 odd delete-contact rewrites, push `fix/enrich-live`
- [x] Brev launcher `scripts/brev_halo.py` (prep/smoke/train/serve, detached runs, stop-on-failure) — PR #20. Smoke: `brev login && python3 scripts/brev_halo.py smoke --stop-after`
- [x] MCP server remote-ready behind Cloudflare named tunnel `phoneref` → **phoneref.etiage.dev** (`scripts/mcp_tunnel.sh`); spec 2025-11-25, token required, structured confirmations, `PHONEREF_MCP_CONFIRM=local` Mac dialog — PR #21 (15 security/code findings fixed)
- [ ] Connect Grok Bot to https://phoneref.etiage.dev/mcp (check it can send a Bearer header; OAuth-only would need work), then base Inkling via Nebius as the policy
- [ ] `AndroidControl`: adapter exists but no test data is downloaded (official release is large GCS TFRecords); decide whether to convert a small slice or drop it
- [ ] Run **10-minute Halo smoke test** on 1× H200 (Modal/Brev) with `Inkling-2-Mini` LoRA + fixed seed (by **Dec 3**)
- [x] **Dec 2 check (Halo staff notes via Discord):** (1) GPU: Brev now needs ≥ 96 GB (H200 only). 80 GB H100 would OOM on packed 8,192-token blocks (~85 GiB), 94 GB H100 NVL has no headroom. Modal already pins H200; RTX PRO 6000 never runs Mini. (2) "Inkling now trains on thinking and tool calls": no such commit or PR found on `whitecircle/halo` main/competition (Dec 2). Mini support (#263) is already in our `hopper-1.3.0` image (v1.3.0 is 29 commits past it). Our recipe trains every assistant turn (`train_on_completions_only` + `<|message_model|>`, not last-only), and `check_sft_render.py` already fails a row whose tool call falls outside the trained tokens; thinking is off (`reasoning_effort: none`). Open PR #326 (`<|end_message|>` reasoning close) is GRPO-only. Re-check if staff post a branch name. (3) GRPO for Mini stays offline-only unless the NDIF vLLM patch lands
- [ ] Run baseline 3-seed eval on **base `Inkling-2-Mini`** (simulator splits, held-out app, `AndroidControl`, BFCL + IFEval)

## Day 4–7: Halo SFT, Optional GRPO Stretch & Real iPhone Demo (Dec 4–7)
- [ ] **Failure-driven data (after base eval):** read base `Inkling-2-Mini` failures per category/check in `phoneref eval` and reweight generator sampling toward them (training mix only; eval splits unchanged)
- [x] Glaive converter (`feat/glaive-slice`): `phoneref glaive-slice` → 400 rows (240 tool call / 100 no tool fits / 60 chat), 185k tokens, decontaminated (drops 37,918 shared-function-name, 1,514 n-gram, 25 exact rows); `export-halo --extra-rows`; Modal prep builds `train-mix.jsonl` (4,351 rows, 9.04M tokens, 0 render failures in Halo's image); recipe `phoneref-sft-full-mix`
- [ ] **General tool-use slice (anti-forgetting):** mix ~300–500 general rows into the full SFT set: open function-calling conversations (incl. "no tool fits" → answer in text) + a little plain chat, same Halo row format, `reasoning_effort: none`. Never BFCL/IFEval items: decontaminate against both (exact + near-duplicate prompt/function-name match) and log it in the manifest. Source: `glaiveai/glaive-function-calling-v2` (Apache-2.0, ungated, 112,960 rows; checked Dec 1: 1 exact prompt match with BFCL ("Hi there!"), 4.2% of rows share a generic 8-gram with a BFCL/IFEval prompt, 71 function names shared with BFCL e.g. `calculate_bmi`) → drop all of those rows, still ~70k left to sample from. `Salesforce/xlam-function-calling-60k` is CC-BY-4.0 but gated (name/affiliation form) and its card says "research purposes only"; skipped unless George accepts the gate. Check with BFCL irrelevance + IFEval that the 500-row run without it vs the full run with it doesn't regress
- [ ] **Stage 1 SFT:** Train `Inkling-2-Mini` LoRA in Halo on 1× H200 (fixed seed, logged exact command)
- [ ] Evaluate SFT checkpoint (3 seeds, tool calls/task, `ask_user` precision/recall, unsafe-action rate, tool-repeat loop rate, `AndroidControl`, BFCL + IFEval)
- [ ] **Dec 5 Gate:** If SFT is green by end of Dec 5, run **GRPO stretch** as *offline* GRPO only (Halo refuses adapter sync / live-rollout GRPO on Inkling-2-Mini) (passing-only efficiency penalty + correct-ask reward / unnecessary-ask penalty + optional White Circle trajectory scoring); otherwise run targeted SFT v2 data fixes
- [ ] **Dec 7 Freeze:** Lock final checkpoint — no more training after Dec 7
- [ ] Run **30–50 tasks live on iPhone 14 Pro** (base vs post-trained), save logs, and record side-by-side videos
- [ ] Wire `iphone_do` MCP server with **Grok Bot** (recommended; OpenClaw only if Grok can't auth) and record live end-to-end demo
- [ ] Export quantized host-side GGUF (`2.6bpw` / `Q4_K_M`) and verify local speed + accuracy retention

## Day 8–10: Reproducibility Audit & Submission (Dec 8–10, 2:59 PM PT)
- [ ] Clean-room test of one-command Linux eval runner (3 seeds + `--fresh-seed`) and fixed-seed Halo recipe
- [ ] Publish LoRA adapter + quantized GGUF + **Model Card** on Hugging Face
- [ ] Publish dataset + generator scripts + **Dataset Card** on Hugging Face
- [ ] Build interactive writeup & trace viewer on **Lovable** (with real iPhone videos & full scorecard)
- [ ] Draft X launch thread for review
- [ ] Push `competition/submission.yaml` and `SUBMISSION.md` to public Halo fork at least 6 hours before **Dec 10, 2:59 PM PT**
