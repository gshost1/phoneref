# White Circle Halo Hackathon — Project Context

**Created:** 2026-12-01 (3:20 PM PT)  
**Updated:** 2026-12-01 (7:25 PM PT)  
**Deadline:** Dec 13, 2026, 2:59 PM PT / 11:59 PM CET (moved from Dec 10)  
**Workspace:** GitHub `gshost1/phoneref`; clones on `keysrs` (`/home/george/Projects/halo-hackathon`) and `MacBook Air` (`/Users/Shost2/Projects/halo-hackathon`).  
**Execution Plan:** See `PLAN.md` and `HANDOFF_IPHONE.md` (teammate's real-iPhone runbook).

## Goal & Direction (Locked)
- **Update (Dec 6):** deadline moved to **Dec 13**; **iPhone-only** app focus; **`ljang0/iOSWorld`** is the benchmark for Dec 7 (Matthew has iOS Simulators); Slack @-mention fixes dropped (official Slack API/MCP exists).
- **Competition:** White Circle Halo competition (accepted, Dec 1–13, 22 tracks, multi-track entry allowed).
- **Primary Tracks:** `track: "ft-inkling"` (**Thinking Machines — Best Inkling Post-Training**), **Hugging Face — Best HF Post-Training**, **Overall / AWS** (+ stackable `partner_tracks`: **Modal**, **Nebius Token Factory**, **OpenRouter**, **Lovable**, optional **Baseten** & **White Circle**).
- **Pitch:** **"Local hands for cloud brains"** — give **Grok Bot** private, fast iPhone control via one remote Streamable HTTP MCP server (`phoneref mcp` behind a **Cloudflare Tunnel** + bearer token) exposing `iphone_do` / `iphone_reply`, backed by local **`Inkling-2-Mini` LoRA** + **`Derrors/iphone-control`**.
- **3-Layer Architecture (Locked):**
  1. **Top (Cloud Brain → Local Host):** `Grok Bot` → HTTPS Cloudflare Tunnel + bearer token → `phoneref mcp` (`iphone_do`, `iphone_reply`, `iphone_cancel`).
  2. **Middle (Our CLI & Model Schema):** `phoneref` CLI + local `Inkling-2-Mini` speaking a compact ~8–10 tool `@eN`-ref schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`) — shrinks prompt 3–5× vs raw `iphone-control` JSON.
  3. **Bottom (Swappable Backend):** `Python Simulator` (train/eval) **or** `Derrors/iphone-control` (real iPhone 14 Pro, always `IPHONE_CONTROL_LANG=en`).
- **Owner Split (Locked):**
  - **George:** Halo training/eval, `phoneref` schema/CLI/MCP, Python simulator, parametric generator, Cloudflare Tunnel + Grok Bot integration, HF/Lovable submission.
  - **Teammate:** All real iPhone 14 Pro work via `Derrors/iphone-control` (screen dumps, 20–30 real traces, 30–50 live benchmark runs, demo videos) — see `HANDOFF_IPHONE.md`.
- **Halo Repo Findings (Verified Dec 1 on `whitecircle/halo` `competition` branch):**
  - Ready single-GPU recipe: `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` (loads in 13s on 1× H200; LoRA r16 on attention `q/k/v_proj`, `relative_position_bias`, `o_proj`; 7.3k tokens = 81.5 GiB, 9.8k tokens = 91.5 GiB).
  - **Inkling-2-Mini limits (verified Dec 1 in `agent-docs/models/inkling2.md`):** "no engine run has served Mini's adapters" and Mini **refuses adapter sync**, so environmental/async GRPO with live vLLM rollouts is out for Mini; only **offline GRPO** (no server) remains as a stretch. Eval of trained adapters uses our own transformers+PEFT endpoint (`scripts/hf_openai_server.py`), not vLLM.
  - **Chat template (verified Dec 1):** always renders a "Thinking effort level" line (default 0.9); our SFT rows and the eval client pin `reasoning_effort: none` (rendered as 0). Tool calls render as `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}`; Halo parses JSON-text arguments into objects.
  - Multi-turn RL supported natively via `async-grpo` (but see the Mini limits above) (`agent-docs/training-methods/async-grpo/environments/protocols/native-tool-use.md` and `mcp.md`), plus White Circle reward docs (`agent-docs/training-methods/grpo/rewards/whitecircle.md`).
  - `competition/submission.yaml` requires: `track: "ft-inkling"`, `partner_tracks`, `finetune.{checkpoint, recipe, command, dataset, dataset_code, generated_with, eval_command, eval_data, post}`, `writeup` (Lovable or HF Space with mandatory **"Platforms used"** section), and `final_review: true` on the last pushed commit.
- **Target model:** **`thinkingmachines/Inkling-2-Mini`** (26.4B MoE / 3.4B active, looped transformer, 1M context, Apache 2.0).
  - *Why Inkling-2-Mini over Qwen3.5-4B:* iOS sandboxing prevents any app from running cross-app accessibility control standalone on an iPhone (`iphone-control` always requires a Mac/Linux host over USB/Wi-Fi). Since inference runs host-side anyway (Ora `2.6bpw` GGUF = 8.45 GB, 97.9% retention on a 16 GB+ host), `Inkling-2-Mini` is far stronger, has a ready single-H200 LoRA recipe in Halo, unlocks the **Inkling partner track**, and has **zero existing phone-use fine-tunes** (verified Dec 1 via HF API + Firecrawl).
  - *Watch-out:* Early community Inkling-2-Mini LoRAs had a known failure mode of repeating the same tool call in loops — explicitly filter and track loop rate in eval.
- **Control layer:** [`Derrors/iphone-control`](https://github.com/Derrors/iphone-control) — 18-tool accessibility-tree MCP server on Mac/Linux (iOS 27+ native zero-signing; iOS 17–26 auto-signed WDA; USB + Wi-Fi). Key efficiency tools: `iphone_list_elements`, `iphone_tap_element`, `iphone_batch`, `iphone_scroll_collect`, `iphone_open_url`, `then: "elements"`, plus `ask_user`.
- **Non-accessible app fallback:** `iphone_open_url` deep links + native Apple Vision OCR (`VNRecognizeTextRequest`, ~50 ms) into the same element-list format.
- **Hardware on hand:** iPhone 14 Pro (works with `iphone-control` on iOS 17+), MacBook Air (8 GB — fine for dev/control; 16 GB+ Mac or `keysrs` Linux host needed for local 8.45 GB GGUF demo), 1× H200 (≥ 96 GB; 80 GB H100 OOMs on packed 8k blocks) via Modal or Brev credits for training & eval.

## Key Research & Review Findings
- **[PhoneBench](https://arxiv.org/html/2611.41383v1) (Nov 2026):** Android screenshot-only benchmark. Frontier models (GLM-5.3-Flash 10.5%, Inkling-2-Small 10.3%) pass 79–89% of ordinary steps but fail **value-carrying cross-app steps (6–18%)** (picking outdated/look-alike distractors) and **almost never call `ask_user`** (Inkling-2-Small asked in 2/60 episodes). Fine-tuning Qwen3.5-9B for 1 epoch on **3,313 code-graded trajectories** jumped AndroidWorld 36.3% → 64.1%, MobileWorld 8.0% → 44.0%, and PhoneBench-Hard 0% → 7.9%.
- **Existing datasets:** Android accessibility-tree datasets exist (`AndroidControl`, `MobileViews`), **zero public iOS accessibility-tree trajectory datasets exist**. Keep `AndroidControl` test split **out of training** as an external zero-shot eval.
- **Opus 5.5 Plan Review (incorporated):**
  - Run model host-side (not on iPhone), pick **one** cloud agent (Grok Bot *or* OpenClaw), make **GRPO a Dec 5 gated stretch goal** and freeze an SFT-submittable package by Dec 7.
  - Generate core optimal trajectories **directly from the task generator** (balanced must-ask vs don't-ask + distractors), using Nebius/OpenRouter open-weight models only for realistic phrasing/reasoning diversity.
  - Make simulator judge-proof: replay 20–30 real iPhone traces, run 30–50 live iPhone tasks with videos, ship a seeded fresh-item eval generator, hold out an entire app/layout, and add `AndroidControl` external eval.
- **Agent integration:** **Grok Bot** and **OpenClaw** support custom remote MCP servers today; **Instinct** is closed/invite-only (no confirmed public custom MCP — cite as category, demo on Grok Bot *or* OpenClaw).

## Submission Requirements (All Public by Dec 13, 2:59 PM PT)
1. Checkpoint/LoRA adapter on Hugging Face (+ quantized GGUF + Model Card)
2. Recipe: Halo config, fixed seed, exact command
3. Full training dataset + generator scripts + Dataset Card
4. One-command Linux eval runner (3 seeds + `--fresh-seed` unseen items + `AndroidControl` external eval + BFCL/IFEval regression check)
5. Interactive writeup on Lovable (or HF Space) + real iPhone 14 Pro videos + X post draft
6. Push `competition/submission.yaml` and `SUBMISSION.md` to public Halo competition fork

## Team & Credits (as of Dec 2, 2026)
- **Dec 2:** partner credits received except **Modal** (still waiting) and **NVIDIA Brev** (opens Dec 3, applying then). Nebius Token Factory and Baseten give model-API calls only, no raw GPU, so training GPUs come only from Modal or Brev. Lines below are the Dec 1 snapshot.
- **Teams:** 2 people (credits poolable; Modal workspace `gshost1`).
- **In:** OpenRouter ($15), Firecrawl (11,000 credits), Meta (100), OpenAI (100).
- **Redeem soon:** Mistral $100 + 2 months Vibe (**redeem by Dec 3**).
- **Waiting on partner:** Modal ($200 × 2), Baseten (under review), Nebius Token Factory ($100 × 2, batch Dec 2), Hugging Face (automatic).
- **Bugged / Open:** White Circle ($500 promo Discord ticket), Lovable (100 EUR-only fix).
- **Not open yet:** NVIDIA Brev (opens Dec 3).
