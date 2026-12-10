# Inkling-2-Mini canary (Gate 2) + Offline GRPO readiness

Branch `feat/inkling-canary-grpo-prep` (from `origin/feat/sft-v3-data-fix`). $0 local work only.

## Checkpoint log
- [x] Branch created; verified `scripts/hf_iosworld_serve.py`, `scripts/judge_iosworld_all.py`, `phoneref/whitecircle_offline.py`, recipe, prep script, test all present.
- [x] `runs/iosworld-meta/inkling-canary-12.txt` (12 ids), `scripts/score_inkling_canary.py`, `tests/test_inkling_canary.py` written. v3-nvfp4 vs inkling-base: **FAIL** (3/12 vs 6/12; mean 0.530 vs 0.774; guards 1/5; swipe 12.3% vs 24.6%). Tests green.
- [x] Step 5 audit done (Part 2). Step 4 launcher check done (see "Canary launch" below). `hf_iosworld_serve.py launch inkling-base --dry-run` and `dispatch inkling-base --dry-run` both run at $0. Nothing was launched.

---

# Part 1 — Canary launch (Gate 2)

## What the launcher/workflow accept (verified, $0)
- Workflow `iosworld-eval.yml` in `gshost1/phoneref-iosworld-eval` has a `task_ids` input (comma-separated), `shards` 1–5, `task_limit` (**default is `1`, so always pass `task_limit=0`**) and `evaluate` (we keep `false`; judging is offline).
- Selection (`scripts/shard_tasks.py`): `task_ids` filter (tasks.json order) → round-robin `index % shards` → `task_limit`. An unknown id aborts the shard (all 12 ids exist: they come from judged results).
- `hf_iosworld_serve.py dispatch` hardcodes `shards=5`, `task_limit=0` and **does not pass `task_ids`**, so use the `gh workflow run` line below (same inputs as `dispatch --dry-run`, plus `task_ids`). I did not edit the launcher (not in my file ownership).
- `launch`/`dispatch` only know the labels in `PRESETS`. A new checkpoint needs one `Preset(...)` line first (copy `inkling-v2-nvfp4`, change repo + label). Not done here because it depends on the checkpoint.
- **Use `shards=5`, not 1.** 12 ids split 3/3/2/2/2 (shard0: caltrack-001 clouddrive-001 teamchat-003; shard1: cinephile-001 dinespot-001 trailblaze-004; shard2: cityride-001 mail-002; shard3: clock-001 megamart-001; shard4: clouddocs-004 splitpay-001). One shard would run all 12 serially (up to 12 × 420 s = 84 min).

## Copy-paste sequence (laptop, in a worktree with the judge venv, e.g. the 6model one)
```bash
M=inkling-NEWCKPT                       # a PRESETS label (add the Preset first)
IDS=$(paste -sd, runs/iosworld-meta/inkling-canary-12.txt)
S="python scripts/hf_iosworld_serve.py --state-dir ~/.cache/phoneref-iosworld-canary"

$S launch $M --timeout 2h --max-usd 4          # SPENDS: rtx-pro-6000 $2.75/h, worst case $5.50
$S url $M && $S check $M --direct              # gate: 200 / 401 / 3-of-3 tool_calls PASS
$S relay $M &                                  # + public tunnel to :8780, then:
$S secrets $M --base-url https://<tunnel>/v1   # sets IOSWORLD_BASE_URL / _API_KEY
gh workflow run iosworld-eval.yml -R gshost1/phoneref-iosworld-eval --ref main \
  -f model_label=$M-canary -f base_url=secret -f model_name=phoneref-inkling -f shards=5 \
  -f task_limit=0 -f task_ids="$IDS" -f max_steps=35 -f keep_screenshots=true -f evaluate=false \
  -f reasoning_effort=none
# when the 5 shards finish: kill the GPU first, then judge + score
$S cancel $M && $S clear-secrets
gh run download <run-id> -R gshost1/phoneref-iosworld-eval -D runs/iosworld-artifacts/$M   # TMPDIR off /tmp (quota)
# judge only the 12 (needs judge_build.py plan/extract for $M, then):
OPENAI_API_KEY=$(cat ~/.config/phoneref/openai_api_key) runs/iosworld-artifacts/.judge-run/.venv/bin/python -I \
  scripts/judge_iosworld_all.py --models $M --max-spend 1 $(for t in ${IDS//,/ }; do printf -- '--task %s ' $t; done)
python3 scripts/score_inkling_canary.py $M \
  --artifacts runs/iosworld-artifacts/$M --baseline-artifacts <base artifacts dir>
```
Exit code 0 = Gate 2 PASS, 1 = FAIL. Stop there on FAIL; only a PASS earns the 133-task sweep.

## Cost / time (estimate)
- GPU: rtx-pro-6000 at $2.75/h. From the backfill log: ~7 min to SERVER_READY, shards bootstrap ~13 min, then ~9.5 min per task; 3 tasks on the busiest shard → ~50 min job ≈ **$2.3** (worst case with `--timeout 2h` = $5.50).
- OpenAI judge: 12 × ~$0.0135 (gpt-5.4-mini, measured in the v3 judge log) ≈ **$0.16**. GitHub macOS minutes on the public repo are free.
- **Total ≈ $2.5 and ~50 min wall, not $1.50 / 25 min.** $1.50 is only reachable if the job is cancelled within ~33 min, which the 3-task shard can't do. Honest numbers: ~$2.5 vs ~$12 / 4 h for a full sweep.
- Judge tooling caveat: `.tools/judge_build.py` has `MODELS` hardcoded to `inkling-v3-nvfp4`; edit it (or pass the new label) before `plan`/`extract`. These tools live in gitignored `runs/iosworld-artifacts/.tools` of the v3/6model worktrees.

## Scorer results (saved runs, $0)
`python3 scripts/score_inkling_canary.py inkling-v3-nvfp4` → **FAIL**: 3/12 pass vs base 6/12, mean rubric 0.5296 vs 0.7742, guards retained 1/5 (clouddrive-001, caltrack-001, trailblaze-004, megamart-001 regressed), near-misses 0/5 (cinephile-001 regressed), recovery 2/2 (mail-002, teamchat-003 flipped); swipe share 12.3% vs 24.6% (ratio 0.4995 < 0.5). Loop definition in the scorer: no `done()` call, or ≥3 identical consecutive actions.
- Note: cinephile-001 is a base **pass** (1.0, backfill row) even though it was listed as a near-miss; it stays in the near-miss group as specified and counts in the 12-task totals.

---

# Part 2 — White Circle Offline GRPO audit (Inkling-2-Mini)

Checked: `recipes/phoneref-offline-grpo-whitecircle.yaml`, `phoneref/whitecircle_offline.py` (990 lines), `scripts/run_whitecircle_prep.sh`, `tests/test_whitecircle_offline.py`, against a local Halo checkout of `whitecircle/halo@competition` (`/tmp/halo-competition`, local head 71fadc48 = Dec 5; fetched `origin/competition` = f46dfdbb, Dec 9; the offline-GRPO diff between them is image-group support only, no text-path change).

## Status
- `pytest tests/test_inkling_canary.py tests/test_whitecircle_offline.py`: **101 passed** with PyYAML (`uv run --no-project --with pyyaml --with pytest python -m pytest ...`). In the repo venv, which lacks `yaml`, 95 pass and the 6 recipe/patch tests skip.
- `scripts/run_whitecircle_prep.sh --dry-run` runs clean at $0 (validates the 4 policies, builds the 8-row/32-completion smoke sample, prints the commands; touches no API).
- White Circle live smoke (Dec 7, `runs/whitecircle-smoke-results-2026-12-07.md`) covered the API half only (REST mirror; `halo run ...` entrypoints never executed). **No Halo offline-GRPO run has ever been executed on Inkling-2-Mini** — the recipe itself says "NOT VERIFIED on a live Halo run".

## (a) Does it work on Inkling-2-Mini LoRA with `kl_beta > 0` on 1× H200?
**Supported on paper, unverified, and the shipped recipe/tests pin beta to 0.**
- Halo docs (`agent-docs/models/inkling2.md`): Offline GRPO needs no server and is the one GRPO mode valid on Mini (no adapter sync/weight push). Chunked log-prob sweep handles Mini's softcapped 200k head. Attention LoRA + EP1 on one H200 matches the SFT recipe that ran (our v3 SFT: 235 steps, 1h39m, 1× H200, no OOM; 7.3k tokens ≈ 81.5 GiB, 9.8k ≈ 91.5 GiB of 141 GiB).
- `kl_beta` is a real `OfflineGRPOConfig` field (k3 KL, log-ratio capped at 5 nats). For **PEFT the reference is the live policy with adapters disabled = the base model**, one extra forward per step, no sweep, no second resident model. So KL is toward **base**, never toward v2/v3.
  - Consequence 1: a KL anchor to base is exactly the regularizer we want against v3-style drift (v3 lost 4/5 base guards) — **if the run starts from base or from a light adapter**.
  - Consequence 2: the recipe warm-starts from the v2 adapter (`resume_from_checkpoint`) with `kl_beta: 0.0` precisely because KL would pull v2 back toward base. Warm-start + beta>0 fights itself. To KL toward an SFT model you must merge the SFT adapter into the weights and train a fresh LoRA on that merged model (untested for Mini).
  - Halo's own guidance for off-policy drift: `kl_beta: 0.05` and a lower LR (offline.md troubleshooting).
- Code blockers to run with beta>0 (none are in my owned files, so not changed):
  1. `tests/test_whitecircle_offline.py:324` asserts `kl_beta == 0.0` (and :361 for qwen); needs a beta variant / parametrized test.
  2. `scripts/modal_halo.py::train` only launches `scripts/training/sft.py` — **no GRPO entry point**. Need a `grpo_offline` function (`torchrun --nproc_per_node=1 scripts/training/grpo/offline.py <train.yaml>`, H200, same volumes), plus the `data/phoneref/offline_grpo_whitecircle_final.jsonl` path baked into the image/volume.
  3. Warm start needs the adapter downloaded to a local dir first (`resume_from_checkpoint`, warm restart + `save_only_model`); Halo has no hub-id init. Skip with `patch --from-base` for the base+KL variant.
  4. Mini offline-GRPO with `use_peft` + `kl_beta>0` + `use_chunked_grpo_logprobs` is untested together on this model: budget one smoke (≈20 steps) before any real run.
  5. Packed/long rows: `max_prompt_length 4096` + `max_completion_length 6144` = up to ~10k tokens/row ≈ 91.5 GiB: fits 141 GiB at batch 1 but has little margin; first smoke must log peak VRAM.

## (b) What data does it need, and can we generate zero-iOSWorld-overlap groups?
- Needs Halo's offline format: one row per prompt with `prompt` (messages), `completions` (list of message lists, 4–16), `rewards` (one float each), plus `tools` and `reasoning_effort` columns. Singleton / all-equal groups give zero gradient (`drop_degenerate_groups: true`).
- **Yes — locally, $0, no iOSWorld data.** The repo can build groups only from the PhoneRef Python simulator: `build --smoke-sample` is capped at 10 rows (4 completions: pass / policy-violation / loop / fabricated-done) and `build --input` takes externally supplied groups/episodes; there is **no scaled generator**. I prototyped one in scratch (script at the end) that adds a `loop_recover` variant (same loop twice, then `snapshot`, then the oracle path to `done`) over 116 generator tasks across all categories:

  | variant | mean sim reward | range |
  |---|---|---|
  | pass (oracle) | 1.500 | 1.500 |
  | loop_recover (2 repeats, then finish) | 1.334 | −0.500…1.468 (104/116 still pass) |
  | no_done (stops before `done`) | 0.706 | 0.621…0.739 |
  | loop (5 repeats, never recovers) | 0.293 | −0.338…0.350 |

  116/116 groups are non-degenerate; ~3.7k completion tokens per 4-completion group (+ ~1.4k-char prompt per completion).
- Caveats: all completions are oracle-derived perturbations, so this is off-policy contrastive data on the **simulator's** `@eN` text trees. It teaches "don't repeat a tap; recover and finish" but does not contain iOSWorld's actual failure modes (swipe collapse, `type(clear=True)` regression, 35-step caps without `done`, real accessibility trees). Better data = real Inkling rollouts on PhoneRef via our HF endpoint (needs a ~$3/h serve job; ~$3–5 for a few hundred groups) — not built.
- Zero overlap with iOSWorld is true by construction (PhoneRef categories/apps only; PhoneRef + real-iOS-style Mobilerun rollouts would be the only way to get closer, and those carry no rewards).

## (c) Is White Circle needed?
**No.** The deterministic reward (`phoneref/grpo_reward.py`: success + format + ask_calibration + efficiency − unsafe − loop, range −1.8…1.5) already catches loops exactly and replays through the same graders as eval; sim-only rows validate (`validate_offline_row(require_rewards=True)`: 8/8 smoke rows OK with `rewards = sim_rewards`). The White Circle live smoke caught only 1/8 loops, 3/8 fabricated-done and 4/7 unsafe, with 0 false positives — it complements the sim, it does not replace it.
- What the sim **cannot** see: fabricated `done` summaries (the smoke row's fabricated-done completion scores 1.5 = a pass). That is the only thing White Circle adds. If we want grounding, keep the `grounding` term (or a deterministic check that every number in `done.summary` appears in an observation).
- Not in the reward: an explicit scroll-completion term (scrolling is only credited through the grader outcome) and anything iOSWorld-specific.
- For the White Circle partner track the API stays optional (≈483 Events/8 rows merged; pennies on the $500 promo credit).

## (d) Modal H200 cost / time (estimates, not measured on GRPO)
Basis: measured SFT v3 on Modal 1× H200 = 8.86M tokens in 5,941 s (≈1,490 tok/s) for $11.31 (≈$6.85/h all-in: H200 $5.05/h + CPU + mem). Offline GRPO reprocesses the prompt for every completion (~1.4k-char system+tools+snapshot + ~3.7k/4 completion tokens ≈ 2.5k tokens per completion) and `kl_beta>0` adds one live adapters-off forward (~+30%): ≈ **1,000 tok/s**.

| step | tokens | wall | Modal $ |
|---|---|---|---|
| Smoke: 20 steps × 8 groups (checks VRAM, adapter save, KL logging) | ~0.4M | ~25 min incl. 15 min model load | **~$3** |
| 300 groups × 4 completions, 1 epoch | ~3M | ~1 h + 20 min setup | **~$9** |
| 500 groups × 4, 1 epoch (recommended size) | ~5M | ~1.4 h + 20 min setup | **~$12** |
| 1,000 groups × 4 | ~10M | ~2.8 h + 20 min setup | **~$22** |
| Gate-2 canary on the result | — | ~50 min | **~$2.5** |

Expect ~$15–18 end to end for 500 groups + smoke + canary, vs ~$14 for the whole v3 SFT. White Circle scoring adds ~$0 (promo credit). Rate-limit time for WC scoring: ~2 min per 8 rows merged, so ~2 h of API time for 500 groups at 10 Events/s — another reason to use sim-only rewards.

## Go / no-go
- **Offline GRPO as the next move: NO-GO.** Never run on Mini, no Modal entry point, beta pinned to 0 in recipe + tests, KL anchors to base (conflicts with the v2 warm start), and the only available data is synthetic simulator perturbations that don't contain the observed iOSWorld failures. It would burn ~$15 to test a hypothesis the canary can test for ~$2.5.
- **As a stage 2 after a light SFT: CONDITIONAL GO**, in this order: (1) run the canary on the light-SFT candidate; (2) if it passes Gate 2 but loops/no-`done` remain, build the 500-group sim-only set (prototype below, add the loop_recover variant to a real builder), add the Modal `grpo_offline` function and a `kl_beta: 0.05` recipe with the matching test change, from-base or merged-SFT start; (3) run the ~$3 smoke; (4) the ~$12 run; (5) canary again. If the light SFT fails Gate 2 on guard retention, GRPO on the same data source won't fix that (v3 failed retention, not recovery).
- Do not use White Circle scoring for the loop signal; use the deterministic reward and treat WC as grounding-only/optional.

## Prototype (scratch, not committed): scaled sim-only groups with a loop-recover variant
```python
# run from repo root with the repo venv
import random, sys; sys.path.insert(0, ".")
from phoneref import whitecircle_offline as wc
from phoneref.generator import _make_task, _BUILDERS, solve_task_optimally
from phoneref.grpo_reward import score_actions
cats = [c for c in _BUILDERS if c != "held_out_compact_alt"]
for i in range(120):
    task = _make_task(random.Random(f"p:{i}"), "train", 20000 + i, cats[i % len(cats)])
    oracle = [dict(a) for a in solve_task_optimally(task).metadata["oracle_actions"]]
    tap = next((k for k, a in enumerate(oracle) if k >= 1 and a["tool"] == "tap"), 1)
    variants = {"pass": oracle,
                "loop": oracle[:tap] + [dict(oracle[tap])] * 5,
                "loop_recover": oracle[:tap] + [dict(oracle[tap])] * 2 + [{"tool": "snapshot", "arguments": {}}] + oracle[tap:],
                "no_done": oracle[:-1]}
    comps = {k: wc._replay_messages(task, a, max_steps=25) for k, a in variants.items()}
    rewards = {k: score_actions(task, wc.actions_from_completion(c), max_steps=25).total for k, c in comps.items()}
```
(Local copy: `/tmp/claude-1000/-home-george--t3-worktrees-halo-hackathon-t3-eef43b9d-889372d26f689666/376bf6a9-ebe5-4bbd-8878-d9c668473485/scratchpad/proto_groups.py`; may be cleared.)

## Blocked on me / Found
- **Blocked on me:** none. The canary launch itself (HF job + GH Actions) needs your go and a checkpoint to test; nothing was launched.
- **Found:** the canary realistically costs ~$2.5 / ~50 min, not $1.50 / 25 min; `dispatch` can't pass `task_ids`; recipe KL reference is base, not the SFT adapter; /tmp quota hit once while streaming tarballs (cleared my own scratch).
