# Halo Hackathon — Tasks

**Deadline:** Dec 13, 2026, 2:59 PM PT / 11:59 PM CET (moved from Dec 10)  
**Plan:** See `PLAN.md`

## Update (Dec 6): scope and benchmark decisions
- **App focus: iPhone-only.** Other platforms/app targets are out of scope for the remaining time.
- **Benchmark for Dec 7: `ljang0/iOSWorld`** (Matthew has iOS Simulators; adapter work and `HANDOFF_IOSWORLD.md` live on branch `feat/iosworld-adapter`).
- **Dropped: Slack @-mention fixes.** Slack has an official API/MCP, so we do not chase UI-level @-mention handling.
- Phase 0 landed on main: Qwen3.5 serve/tool-call parsing (#36), Qwen3.5-4B SFT recipes + render gate (#37), SFT v2 seeds 202/303 eval + replay scorecard (#38).

## Overnight 2026-12-06 results
Landed on main: #36–#49; this pass adds the numbers; numbers in `runs/benchmark-scorecard-2026-12-06.md`, `runs/inkling-overnight-results.md`, `runs/qwen35-overnight-results.md`, `runs/mac-local-qwen-results.md`, `runs/failure-forensics-2026-12-06.md`.
- [x] Inkling-2-Mini v2 NVFP4 (vLLM, RTX PRO 6000) vs base: phoneref 98.67% vs 74.45%, unsafe 0% vs 19.5%, parity gate PASS; private HF repos `phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}` (GGUF 22.9 GB, CPU smoke only)
- [x] Qwen3.5-4B SFT vs base (L4 vLLM): phoneref 96.0% vs 58.4%; private repos `phoneref-qwen35-4b-sft-{lora,bf16,gguf,mlx}`
- [x] Real-iOS trace replay scorer (30 traces / 113 steps, `scripts/replay_real_ios_traces.py`) wired into `eval_all.sh`
- [x] Mac zero-cloud launcher (`scripts/mac_local_qwen.sh`): MLX 4-bit on MBA M2 8 GB, decode 27.6 tok/s, peak 4.4 GB, step p50 3.64 s / p95 8.64 s, 3-seed pass 0.860 (49/50/50 tasks, concurrency 1, not strictly comparable), real-iOS replay step 47.8%
- [x] 5-way scorecard + charts (Mac column filled), failure forensics, submission drafts (`competition/`, `SUBMISSION.md`) and 7 model cards filled with real numbers; cards uploaded as README.md to the existing private HF repos (no new repos, visibility unchanged)
- Open follow-ups:
  - [ ] Verify iOSWorld V1–V5 assumptions with Matthew (`HANDOFF_IOSWORLD.md`), then run the iOSWorld eval
  - [ ] `then: "elements"` (iphone-control) is unverified on real hardware
  - [ ] **Inkling v2 regressions:** BFCL 78.0% vs 87.2% base (n=600), IFEval prompt-strict 68% vs 73% (n=100), strict real-iOS replay step 61.1% vs 66.4% (type/args errors). Decide: more general-tool-use mix, a replay-aware data fix (see failure-forensics §5), or disclose as is
  - [ ] `mlx_lm.server` only serves the model name `default_model` (clients must send it); fine for the launcher, a quirk for any generic client
  - [ ] Halo template fields: partner-track slugs, whether Hugging Face is a partner slug, Baseten/White Circle, `final_review` (all marked "George: verify against Halo template" in `competition/submission.yaml`)
  - [ ] Make code repo and dataset public (and decide dataset org), add per-category dataset counts to the dataset card, Lovable writeup + link, X post, real-iPhone videos
  - [ ] Unseen fresh seed 20261213 and AndroidControl external eval were not run; live iPhone 14 Pro runs (30-50 tasks) not done
  - [ ] `scripts/make_scorecard_charts.py` latency chart title still says "Mac pending" (hard-coded; scorecard data now has the Mac column)

## Day 1–2: Unblock Halo, Credits & Real iPhone Capture (Dec 1–2)
- [x] **(George)** Redeem Mistral $100 + 2 months Vibe before **Dec 3** (done Dec 1)
- [x] **(George)** Partner credits received except Modal and Brev (Dec 2). Nebius and Baseten are model-API only (no raw GPU): use them for enrichment / API inference, not training
- [x] **(George, Dec 3)** GPU for training: Modal ($200 × 2, workspace `gshost1`) credits landed! Smoke test passed on 1× H200 in 4m 8s (`phoneref-sft-500-20261204-071605-smoke`)
- [x] **(George)** Create shared GitHub repo (`gshost1/phoneref`, issues `#1–#8`)
- [ ] **(George)** Run Halo `competition/setup.sh` (creates private `halo-private` + public fork, installs the competition GitHub app: needs you in the browser)
- [x] **(George)** Inspect Halo repo (`competition/submission.yaml`, `setup.sh`, `agent-docs/models/inkling2.md`, `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, and confirmed `async-grpo` supports custom native-tool-use/MCP environments)
- [x] **(George)** Install `iphone-control 0.3.4` (`IPHONE_CONTROL_LANG=en`), pair iPhone 14 Pro (iOS 27.2.1, native AX+HID), and merge PR #9 with 19 sanitized real iOS snapshots (`data/real_ios/snapshots/`)
- [x] **(Teammate, Dec 3)** 28 more real-phone snapshots on an iPhone 15 Pro (iOS 27.2.1, same 393x852 points): Messages threads with received codes/time/address, Mail (11 screens), Reminders, Weather, App Store, Photos, Maps from a message address, Contacts delete confirmation, Notification Center. Tagged `"source": "real-iphone15pro"`; fills the Messages/Mail/Maps gaps the Mobilerun cloud batch (PR #24) couldn't. Banners aren't exposed to the accessibility tree, so Notification Center stands in for them
- [ ] **(Teammate)** Check host RAM on teammate's Mac/Linux box (confirm 16 GB+ host for local 8.45 GB Ora GGUF demo)
- [x] **(Teammate)** Follow `HANDOFF_IPHONE.md`: record 20–30 real task traces on iPhone 14 Pro (held out of training as real-phone test set)
  - Dec 3: 20 traces / 60 steps in `data/real_ios/traces/` (issue #3), recorded on a **Mobilerun cloud iPhone (iOS 27)**, not the iPhone 14 Pro, dummy contacts only. Gaps: no Mail/Maps (stubs on the cloud device), no Messages threads with content (would need real SMS), focused fields read `•••`, no element sizes. Re-record a few on the 14 Pro if sizes matter for replay.
  - Dec 3 (PR #27): plus 10 real-phone traces (53 steps, iPhone 15 Pro) recorded with `scripts/record_ios_trace.py`: received code, message to Calendar, message address to Maps (ask which city), Mail compose, search and reply, Reminders add and complete, Weather, and Dark Mode (same task as #24's cloud trace). Found: "Open in Maps" goes to the default maps app (Google Maps here) via a confirmation prompt; Calendar's "Describe Event" field parses date, time and place; Light/Dark selection isn't exposed to the accessibility tree; tapping the center of a reply body puts the cursor inside the quoted text, so the recorder's `type --no-tap` types at the cursor Reply already placed; `phoneref/backend.py` `type_text` calls `iphone_key`/`iphone_type`, which iphone-control 0.3.5 doesn't have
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
- [x] **Enrich delete-synonym fix + OpenRouter re-enrichment pass (`fix/enrich-live`):** accepted delete synonyms in `ask_user_policy`, stopped forcing literal `"delete"` in the rewriter prompt, protected word-boundary metadata entities (`title`/`date`/`first_name`/`last_name`/`subject`), and hardened live HTTP/retry handling. Re-ran all 1,059 `safety_delete_*` rows on OpenRouter `z-ai/glm-5.4` (1,051/1,059 enriched, ~$1.02 — OpenRouter rejected `reasoning.enabled=false` and ran default reasoning). Merged into `data/enrich/`: **4,235/4,248 enriched (99.7%)**, 13 fallbacks, 0 entity failures, 0 clunky UI-hint rewrites, 4,248/4,248 SFT grade-passed, 3,995/3,995 Inkling template render OK (sha256 `295cd9a6...`)
- [x] **Training data on HF (Dec 3):** private dataset `gshost1/phoneref-ios-sft` updated to **v2** @ `fb3407a9` (PR #33 sim-real gap closure + OpenRouter PrimeIntellect `z-ai/glm-5.4` rewording with `reasoning.effort=minimal`, $1.07: 3,621/4,468 reworded, 847 safely reverted, 4,468/4,468 grade-passed, 0 eval/fresh overlap → Halo train 4,252 rows, sha256 `e2b19036...`, + 400 Glaive mix = 4,652 rows / 11.19M tokens, max 5,596 tokens, 0 render failures in Modal `prep`, Opus audit **SHIP** in `runs/opus-v2-audit.md`). `scripts/modal_halo.py` pins `fb3407a9`; needs Modal secret `hf-token` while private. Make it public before submission (Dec 13). `scripts/brev_halo.py` still trains on plain generator rows
- [x] Brev launcher `scripts/brev_halo.py` (prep/smoke/train/serve, detached runs, stop-on-failure) — PR #20. Smoke: `brev login && python3 scripts/brev_halo.py smoke --stop-after`
- [x] MCP server remote-ready behind Cloudflare named tunnel `phoneref` → **phoneref.etiage.dev** (`scripts/mcp_tunnel.sh`); spec 2025-11-25, token required, structured confirmations, `PHONEREF_MCP_CONFIRM=local` Mac dialog — PR #21 (15 security/code findings fixed)
- [ ] Connect Grok Bot to https://phoneref.etiage.dev/mcp (check it can send a Bearer header; OAuth-only would need work), then base Inkling via Nebius as the policy
- [ ] `AndroidControl`: adapter exists but no test data is downloaded (official release is large GCS TFRecords); decide whether to convert a small slice or drop it
- [x] Run **10-minute Halo smoke test** on 1× H200 (Modal) with `Inkling-2-Mini` LoRA + fixed seed (Dec 3: 5 steps in 4m 8s, ~14s/step, loss 0.5355, adapter saved to `/runs/ckpt/phoneref-sft-500-20261204-071605-smoke/checkpoint-5`, app stopped cleanly)
- [x] **Dec 2 check (Halo staff notes via Discord):** (1) GPU: Brev now needs ≥ 96 GB (H200 only). 80 GB H100 would OOM on packed 8,192-token blocks (~85 GiB), 94 GB H100 NVL has no headroom. Modal already pins H200; RTX PRO 6000 never runs Mini. (2) "Inkling now trains on thinking and tool calls": no such commit or PR found on `whitecircle/halo` main/competition (Dec 2). Mini support (#263) is already in our `hopper-1.3.0` image (v1.3.0 is 29 commits past it). Our recipe trains every assistant turn (`train_on_completions_only` + `<|message_model|>`, not last-only), and `check_sft_render.py` already fails a row whose tool call falls outside the trained tokens; thinking is off (`reasoning_effort: none`). Open PR #326 (`<|end_message|>` reasoning close) is GRPO-only. Re-check if staff post a branch name. (3) GRPO for Mini stays offline-only unless the NDIF vLLM patch lands
- [ ] Run baseline 3-seed eval on **base `Inkling-2-Mini`** (simulator splits, held-out app, `AndroidControl`, BFCL + IFEval)

## Day 4–7: Halo SFT, Optional GRPO Stretch & Real iPhone Demo (Dec 4–7)
- [ ] **Failure-driven data (after base eval):** read base `Inkling-2-Mini` failures per category/check in `phoneref eval` and reweight generator sampling toward them (training mix only; eval splits unchanged)
- [x] Glaive converter (`feat/glaive-slice`): `phoneref glaive-slice` → 400 rows (240 tool call / 100 no tool fits / 60 chat), 185k tokens, decontaminated (drops 37,918 shared-function-name, 1,514 n-gram, 25 exact rows); `export-halo --extra-rows`; Modal prep builds `train-mix.jsonl` (4,351 rows, 9.04M tokens, 0 render failures in Halo's image); recipe `phoneref-sft-full-mix`
- [x] **General tool-use slice (anti-forgetting):** 400 decontaminated `glaiveai/glaive-function-calling-v2` rows (240 tool call / 100 no tool fits / 60 chat) mixed into v2 `train-mix.jsonl` (4,652 rows / 11.19M tokens); regression still to be verified on BFCL + IFEval
- [x] **Stage 1 SFT (Dec 4):** Trained `Inkling-2-Mini` LoRA (`r=16`, `lora_alpha=32`) in Halo on Modal 1× H200 (`phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`, 173 steps / 1h 13m, `train_loss=0.09055`, eval loss `0.02894` / `99.24%` token acc; Modal stopped cleanly). Clean 8-file adapter pushed to private HF `phoneref/inkling-2-mini-phoneref-lora@aca02a29`
- [ ] Evaluate SFT checkpoint (`checkpoint-173`):
  - [x] **Seed 101 (49 fresh tasks, `--fresh-seed 7 --seeds 101`, `eval/v2-sft/phoneref_seed101_sft.json`):** **97.96%** pass (48/49), **0.0%** unsafe, **0.0%** loops, `ask_user` **F1 0.974** (P 1.00 / R 0.95, 19 TP / 0 FP / 1 FN), 6.15 avg tool calls (oracle 6.35); held-out Clock alarm 10/10, Clock timer 3/3, `compact_alt` 7/7, all 4 safety categories 17/17, disambig 2/3 (`fresh-200003-disambig` failed — skipped Contacts lookup). Opus triage (`runs/v2-seed101-triage.md`): keep `checkpoint-173`, wire trace saving, run seeds 202/303 + BFCL/IFEval before deciding freeze vs v2.1 data fix
  - [ ] Seeds `202` and `303` (with `--traces-dir` enabled — seed 202 has 7 disambig tasks) + BFCL + IFEval (and optional `AndroidControl`)
- [ ] **Dec 5 Gate:** If SFT is green by end of Dec 5, run **GRPO stretch** as *offline* GRPO only (Halo refuses adapter sync / live-rollout GRPO on Inkling-2-Mini) (passing-only efficiency penalty + correct-ask reward / unnecessary-ask penalty + optional White Circle trajectory scoring); otherwise run targeted SFT v2 data fixes
- [ ] **Dec 7 Freeze:** Lock final checkpoint — no more training after Dec 7
- [ ] Run **30–50 tasks live on iPhone 14 Pro** (base vs post-trained), save logs, and record side-by-side videos
- [ ] Wire `iphone_do` MCP server with **Grok Bot** (recommended; OpenClaw only if Grok can't auth) and record live end-to-end demo
- [ ] Export quantized host-side GGUF (`2.6bpw` / `Q4_K_M`) and verify local speed + accuracy retention

## Day 8–13: Reproducibility Audit & Submission (Dec 8–13, 2:59 PM PT)
- [ ] Clean-room test of one-command Linux eval runner (3 seeds + `--fresh-seed`) and fixed-seed Halo recipe
- [ ] Publish LoRA adapter + quantized GGUF + **Model Card** on Hugging Face
- [ ] Publish dataset + generator scripts + **Dataset Card** on Hugging Face
- [ ] Build interactive writeup & trace viewer on **Lovable** (with real iPhone videos & full scorecard)
- [ ] Draft X launch thread for review
- [ ] Push `competition/submission.yaml` and `SUBMISSION.md` to public Halo fork at least 6 hours before **Dec 13, 2:59 PM PT**
