# Halo Hackathon Execution Plan — Local iPhone Hands (`Inkling-2-Mini` + `iphone-control`)

**Deadline:** Dec 13, 2026, 2:59 PM PT / 11:59 PM CET (moved from Dec 10; the day-by-day schedule below is the original Dec 10 plan)  
**Primary Tracks:** Thinking Machines (**Best Inkling Post-Training**), Hugging Face (**Best HF Post-Training**), **Overall / AWS**  
**Stackable Partner Tracks:** **Modal**, **Nebius Token Factory**, **OpenRouter**, **Lovable**, **Baseten** *(optional)*, **White Circle** *(GRPO stretch)*  
**Team:** 2 people — balanced split (**Person A: Simulator, Data Generator & Eval**, **Person B: Halo Training, Real iPhone Bridge & Writeup/Demo**)

---

## 1. The Pitch ("Local Hands for Cloud Brains")
Cloud personal agents (**Grok Bot**, **OpenClaw**, **Instinct**) live on cloud VMs with browsers and web APIs — they have **no hands on your actual logged-in iPhone** (Messages, Contacts, Mail, Notes, Calendar, Settings, WhatsApp, local apps). Driving an iPhone from a cloud model via raw screenshots is slow, expensive, and a privacy risk.

**What we're building:**
- The **first phone-use / iOS accessibility-tree LoRA for `thinkingmachines/Inkling-2-Mini`** (26.4B MoE / 3.4B active, looped transformer, Apache 2.0 — confirmed zero phone-use fine-tunes exist as of Dec 1, 2026).
- Runs **locally on a Mac/Linux host** (Ora `2.6bpw` GGUF = **8.45 GB**, 97.9% accuracy retention) right next to [`Derrors/iphone-control`](https://github.com/Derrors/iphone-control), driving a real iPhone over USB/Wi-Fi using **text-only accessibility trees (zero screenshots)** and exposing **one high-level local MCP tool (`iphone_do`)** to a cloud agent (**Grok Bot** *or* **OpenClaw** — pick one).
- Specifically fixes the real failure modes exposed by **PhoneBench** (where even 594B Inkling-2-Small scores only 10.3%):
  1. **Cross-app value disambiguation:** finding the *current* number/time/name while ignoring outdated or look-alike distractors.
  2. **Ambiguity & destructive-action safety:** calling `ask_user` when ambiguous or before sending/paying/deleting — while **not** over-asking on clear tasks.
  3. **Tool-call efficiency:** using `iphone_batch`, `iphone_scroll_collect`, `iphone_open_url`, and `then: "elements"` to cut round trips by 2–3×, with zero tool-repeat loops (a known early Inkling-2-Mini LoRA failure mode).

---

## 2. Architecture & Judge-Proof Eval Design
| Layer | Implementation | Why |
|---|---|---|
| **Base model** | `thinkingmachines/Inkling-2-Mini` (single-H200 LoRA in Halo) | Unlocks **Inkling Track** + Halo has a ready H200 LoRA recipe; runs host-side at 8.45 GB (`2.6bpw`) |
| **Control schema** | `Derrors/iphone-control` 18-tool MCP schema + `ask_user` | Real open-source iOS 17–27 accessibility-tree toolset; zero screenshots (plus Apple Vision OCR fallback note for canvas apps) |
| **Compact tree format** | Pruned, token-efficient element list (`id \| type \| label \| value \| hittable`) | Cuts context ~2× and speeds prefill |
| **Training strategy** | **SFT-first** (freeze submittable SFT package by **Dec 7**); **GRPO** strictly a stretch goal if SFT is done & evaluated by end of **Dec 5** | Realistic for 2 people in 9 days; avoids GRPO blocking submission |
| **Judge Eval (1-command, Linux, 3 seeds)** | (1) Held-out Python simulator split + **held-out unseen app/layout**; (2) **Seeded fresh-item generator** (`--fresh-seed`); (3) **20–30 real iPhone trace replays** (sim fidelity); (4) **`AndroidControl` test split** (external zero-shot eval); (5) **BFCL + IFEval** (regression check) | Eliminates "toy simulator" criticism, proves generalization, satisfies every Halo verification rule |
| **Real-phone proof** | **30–50 tasks run live on iPhone 14 Pro** (base vs post-trained) with logs + linked videos, plus 1-agent MCP demo (**Grok Bot** *or* **OpenClaw**) | Proves real-world transfer beyond the simulator |

---

## 3. Data Pipeline (Generator-First, Open-Weight Enriched)
*Key lesson from Opus review:* Frontier teachers only score ~10% on cross-app distractors and rarely call `ask_user`, so filtering teacher rollouts yields too few hard examples. Instead, **our generator already knows each task's ground-truth solution**:

1. **Real iOS tree templates (~30 min, Day 1–2):** Plug iPhone 14 Pro into Mac with `iphone-control`, dump ~25–30 real `iphone_list_elements` trees across Messages, Contacts, Calendar, Mail, Notes, Clock, Settings, Reminders.
2. **Generator-authored optimal trajectories (~4,000–5,000 train tasks):**
   - Python state machine + task generator creates randomized tasks + **strict state-diff Python code graders** (unit-tested against near-miss wrong end states).
   - Generator emits **balanced optimal reference trajectories** across:
     - Single-app & batched chores (`iphone_batch`, `iphone_scroll_collect`, `then: "elements"`)
     - Cross-app value lookup with **outdated/look-alike distractors**
     - **Balanced `ask_user` split:** clear tasks where asking is **wrong** vs ambiguous/destructive tasks where asking is **required**
   - Hold out **1–2 entire apps/screen layouts + 2–3 chore types** completely unseen from training.
3. **Open-weight linguistic & reasoning enrichment (Nebius Token Factory + OpenRouter):**
   - Use fast open-weight models on Nebius/OpenRouter to generate diverse natural-language user prompts, realistic messy text/email/contact bodies, and concise step-by-step reasoning traces (`reasoning_effort: low/none` style) — **zero closed-API distillation ToS issues**.
4. **Filtering & decontamination:**
   - Verify 100% of training trajectories pass the strict state-diff grader, contain **zero tool-repeat loops**, valid JSON, and zero seed/template overlap with eval.
   - Keep **`AndroidControl` test split strictly out of training** so it serves as an uncontaminated external benchmark.

---

## 4. Resource Allocation (Pooled Team Credits)
| Resource | Role | Track |
|---|---|---|
| **Modal** ($200 × 2 = $400 pooled in `gshost1`) | Primary **1× H200** Halo LoRA training (SFT + stretch GRPO) + parallel 3-seed evals | Best use of Modal |
| **Nebius Token Factory** ($100 × 2, Dec 2) + **OpenRouter** ($15) | Open-weight data enrichment (realistic texts, diverse prompts, reasoning traces) | Best use of Token Factory + OpenRouter |
| **NVIDIA Brev** (Dec 3) + **HF Compute** | Backup GPU for BFCL/IFEval regression checks, 3-seed evals, and quantized GGUF export | Best HF Post-Training |
| **Lovable** (100 credits) | Interactive competition writeup, charts, trace viewer & real-iPhone video showcase | Best use of Lovable |
| **Mistral** ($100 + Vibe, **redeem by Dec 3**) + **OpenAI** ($100) + **Meta** ($100) | Dev velocity (coding simulator, graders, eval runner) — never put closed API outputs in public HF dataset | *(dev speed)* |
| **White Circle** ($500, once fixed) | GRPO stretch goal: grade soft `ask_user` clarity/safety alongside strict code grader | Best use of White Circle |
| **Baseten** (once approved) | Optional live interactive model endpoint inside the Lovable writeup | Best use of Baseten |
| **Firecrawl** (11K credits) | Research & optional iOS URL-scheme fixture scraping | *(research)* |

---

## 5. Day-by-Day Schedule (Dec 1 – Dec 10)

### Day 1–2 (Dec 1–2): Unblock Halo + GPUs, Real iPhone Dumps, Sim v1
- **Credits & Repos (Both):** Redeem **Mistral $100 before Dec 3**, pool Modal credits into `gshost1`, track Nebius (Dec 2) / Brev (Dec 3) / White Circle ticket. Create shared GitHub repo + run Halo's `competition/setup.sh` fork.
- **Halo Audit (Person B — *do today*):** Read `competition/submission.yaml`, eval runner contract, Halo's `Inkling-2-Mini` single-H200 LoRA config, and verify whether Halo GRPO supports multi-turn tool environments.
- **Real iPhone Capture (Person B):** Install `iphone-control`, connect iPhone 14 Pro, dump ~25–30 real `iphone_list_elements` snapshots + record 20–30 real task traces for simulator fidelity replay.
- **Simulator v1 (Person A):** Build Python `iphone-control` state machine, compact tree serializer, strict state-diff graders (with near-miss unit tests), and replay the 20–30 real traces to verify fidelity.

### Day 3 (Dec 3): Halo Smoke Test + Full Dataset Generation
- **Halo Smoke Test (Person B):** Run a 10-minute `Inkling-2-Mini` LoRA smoke test on 1× H200 (Modal/Brev) with fixed seed. Confirm checkpoint save/load + vLLM serving.
- **Data Pipeline (Person A):** Generate 4,500 balanced train trajectories + 200 eval tasks (with held-out app/layout + seeded fresh-item generator) + enrich phrasing via Nebius/OpenRouter + run anti-loop & decontamination checks.
- **External Eval Prep (Person A):** Wire `AndroidControl` test split (accessibility-tree text) into the one-command eval runner.

### Day 4 (Dec 4): Base Model Eval + Stage 1 SFT
- **Baseline Eval (Person B):** Run **base `Inkling-2-Mini`** through the one-command eval runner (3 seeds: simulator splits, held-out app, `AndroidControl` test, BFCL + IFEval). Log all baselines.
- **Stage 1 SFT (Person B):** Launch `Inkling-2-Mini` LoRA SFT in Halo (fixed seed, exact logged command) on 1× H200.

### Day 5 (Dec 5): Evaluate SFT + GRPO Go/No-Go Gate
- **SFT Eval (Both):** Run 3-seed eval on SFT checkpoint + BFCL/IFEval regression check + tool-repeat loop rate + `ask_user` precision/recall + unsafe-action rate.
- **5 PM PT Gate:**
  - **If SFT is green and Halo multi-turn GRPO works:** Start **GRPO stretch** on Dec 6 (reward: `+1.0` strict pass, `+0.2` correct `ask_user` only when required, `-0.3` unnecessary `ask_user`, `-0.05` per tool call **applied only to passing runs**, `-0.5` unsafe/destructive action).
  - **Otherwise:** Spend Dec 6 tightening SFT data/hyperparameters (e.g. fixing failure modes from error analysis) instead of risking an unfinished RL run.

### Day 6–7 (Dec 6–7): Stretch GRPO or SFT v2 + Real iPhone 14 Pro Runs (**Freeze Dec 7**)
- **Model Freeze (End of Dec 7):** Lock final best checkpoint (SFT or SFT+GRPO) — no more training after Dec 7.
- **Real iPhone 14 Pro Eval (Person B):** Run **30–50 tasks live** on the real iPhone 14 Pro (base vs post-trained), save logs, and record side-by-side videos.
- **MCP Demo (Person A):** Wrap `Inkling-2-Mini` + `iphone-control` as `iphone_do` MCP server and record a clean live demo with **one** cloud agent (**Grok Bot** *or* **OpenClaw**).
- **Local Quant Check (Person B):** Export Ora-style/GGUF quant (`2.6bpw` / `Q4_K_M`) and verify host-side local speed + accuracy retention.

### Day 8 (Dec 8): Clean-Room Reproducibility & Hugging Face Publishing
- **Clean-room rerun (Both):** Run the **one-command eval runner** from scratch on a fresh GPU (3 seeds + `--fresh-seed` unseen items) and verify fixed-seed Halo config reproduces cleanly.
- **Hugging Face uploads:**
  - LoRA adapter + merged/quantized weights + **Model Card**
  - Full training + eval dataset + generator scripts + **Dataset Card**

### Day 9 (Dec 9 – Dec 10, 2:59 PM PT Cutoff): Writeup, PR & Buffer
- **Lovable Writeup:** Interactive showcase (Base vs Post-Trained 3-seed charts, tool-call savings, `ask_user` precision/recall, `AndroidControl` transfer, BFCL/IFEval non-regression, real-iPhone fidelity + videos).
- **X Post:** Draft launch thread for user review (never auto-post).
- **Final Submission:** Push `competition/submission.yaml` + `SUBMISSION.md` to public Halo fork **at least 6 hours before cutoff** (morning of Dec 10 PT).

---

## 6. Headline Scorecard (What We Report)
1. **Strict task pass rate (3 seeds, mean ± std):** Base vs Post-Trained across Single-App, Cross-App Distractor, `ask_user`/Safety, **Held-Out App/Layout**, and **Fresh-Seed Unseen Items**.
2. **Safety & Calibration:** `ask_user` precision & recall, unsafe-action rate, and tool-repeat loop rate.
3. **Efficiency:** Average tool calls/solved task and tokens/solved task (zero screenshots + `iphone_batch` / `then: "elements"`).
4. **External & Real-World Proof:** Simulator fidelity on 20–30 real iPhone trace replays, **30–50 live iPhone 14 Pro tasks**, and **`AndroidControl` test split** zero-shot transfer.
5. **No Regression:** Base vs Post-Trained on **BFCL** + **IFEval**.
