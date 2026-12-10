#!/usr/bin/env python3
"""Build the SFT v4 "Inkling-light" Halo dataset locally (CPU, $0) as one versioned directory.

    python scripts/build_sft_v4.py --v2-wording <v2 train-mix.jsonl> --out data/sft-v4
    python scripts/build_sft_v4.py stats data/sft-v3/halo/train-mix.jsonl data/sft-v4/halo/train-mix.jsonl
    python scripts/build_sft_v4.py --v4-1 --v2-wording <v2 train-mix.jsonl> --out data/sft-v4.1   # v4.1 variant

Why v4 (runs/sft-v4-inkling-design-report.md): v3 (5,749 rows, 235 steps at lr 1e-4) overwrote Inkling-2-Mini's
base navigation and scored below the base model on iOSWorld. v4 is a small, gentle mix that keeps v3's trajectory
fixes and targets the base model's own iOSWorld failures (loops, no multi-scroll reading):

1. `phoneref generate` with profile v4 (seed 42): v2 task stream + reveal/edit + multipart + loop_recovery_pivot +
   long_list_scroll_extract. app_discovery_open and honest_giveup_missing_app are never generated.
2. v2's cached GLM-5.4 wording (scripts/apply_cached_rewording.py, no API calls) on the v2-stream rows.
3. Contamination filter on every PhoneRef row (`iosworld_hits`): no instruction, tool argument or `done` summary
   names an iOSWorld app (word-boundary regex over phoneref.iosworld_adapter.IOSWORLD_APPS), no step runs inside an
   app with an iOSWorld name (Mail, Notes, Clock, Weather share names with iOSWorld apps), and the 22 iOSWorld-only
   app names appear nowhere in the row. Rows that fail are dropped, never edited.
4. Selection (seeded): N per new category, a balanced v2-stream subset (Spotlight rows dropped: step 1 must be
   open_app), at most `--max-not-open-first` of rows whose first call is not open_app.
5. General tool use: decontaminated Glaive v2 (BFCL/IFEval, as v3) minus any row that mentions an iOSWorld app name.
6. Write `<out>/halo/`: train.jsonl (PhoneRef), train-mix.jsonl (+ Glaive), train-500.jsonl (smoke), eval.jsonl
   (v2-category eval, same filter), manifests, and manifest-v4.json last (data_version "v4" + sha256 per file).

`scripts/modal_halo.py` trains on it with PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=<out>/halo.

--v4-1 (recipes/phoneref-sft-v4-1-inkling.yaml): same pipeline, still data_version "v4" / manifest-v4.json (so
modal_halo.py works unmodified), but all 5 ask_user safety categories train (68 rows each = 340, 22.67% of 1,500),
only Spotlight is dropped, and `safety_send_external_email` rows may name the shared stock "Mail" app (instruction,
tool args, `app: Mail` headers). Clock/Notes/Weather and the 22 iOSWorld-only apps stay at zero everywhere; every other
PhoneRef row and every Glaive row keeps the full filter. manifest-v4.json records variant "v4.1".
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from phoneref.chat import REASONING_EFFORT, SYSTEM_PROMPT  # noqa: E402
from phoneref.halo_export import to_halo_row  # noqa: E402
from phoneref.iosworld_adapter import IOSWORLD_APPS  # noqa: E402

DATA_VERSION = "v4"
HALO_FILES = ["train.jsonl", "train-mix.jsonl", "train-500.jsonl", "eval.jsonl"]
MANIFESTS = ["manifest-full.json", "manifest-500.json", "manifest-mix.json", "glaive-slice.manifest.json"]
MARKER = "manifest-v4.json"
RECIPE = "phoneref-sft-v4-inkling-light"
RECIPE_V4_1 = "phoneref-sft-v4-1-inkling"

NEW_CATEGORIES = ("loop_recovery_pivot", "long_list_scroll_extract")
V3_KEPT_CATEGORIES = ("reveal_input_and_edit", "multipart_read_act_verify")
EXCLUDED_CATEGORIES = ("app_discovery_open", "honest_giveup_missing_app")
# v2-stream categories left out of v4: Spotlight starts on Home without open_app (v3 taught Home-screen swipes that
# broke step 1 on iOSWorld); held-out categories never train.
# safety_send_external_email is about composing Mail (and its rows start with ask_user, not open_app): it never trains.
V4_DROP_CATEGORIES = ("spotlight_contact_lookup", "safety_send_external_email")
# Safety / disambiguation (ask_user) categories with no iOSWorld app overlap (Contacts, Calendar, Messages).
# v4 upweights them to ~19% of PhoneRef rows: Gate 1 showed light updates lose the ask_user behaviour first.
SAFETY_CATEGORIES = ("safety_delete_contact", "safety_delete_event", "safety_delete_event_cancel",
                     "disambig_contact_msg")
# v4.1: all 5 ask_user categories train; only Spotlight stays dropped. safety_send_external_email composes Mail, so its
# rows (and only its rows) may name the shared stock "Mail" app (see iosworld_hits(allow_mail_safety=True)).
V4_1_SAFETY_CATEGORIES = ("safety_delete_contact", "safety_delete_event", "safety_delete_event_cancel",
                          "disambig_contact_msg", "safety_send_external_email")
V4_1_DROP_CATEGORIES = ("spotlight_contact_lookup",)
MAIL_SAFETY_CATEGORY = "safety_send_external_email"
# v4.1 quotas (1,500 PhoneRef rows = 365 + 365 + 105 + 85 + 5 x 68 + 240) and output dir, used unless a CLI flag overrides.
V4_1_DEFAULTS = {"out": REPO / "data" / "sft-v4.1", "loop_n": 365, "long_n": 365, "reveal_n": 105, "multipart_n": 85,
                 "safety_n": 68, "safety_ask_first_cap": 22, "v2_n": 240}

IOSWORLD_RE = re.compile(r"\b(" + "|".join(map(re.escape, IOSWORLD_APPS)) + r")\b", re.I)
# Apps whose names are also stock iOS apps: they show up as Home Screen icons / contact-card labels in observations.
IOSWORLD_SHARED = ("clock", "mail", "notes", "weather")
IOSWORLD_NO_MAIL_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in IOSWORLD_APPS if a != "mail") + r")\b", re.I)
IOSWORLD_ONLY_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in IOSWORLD_APPS if a not in IOSWORLD_SHARED) + r")\b", re.I)
_APP_HEADER = re.compile(r"^app: (.+)$", re.M)
GIVEUP_RE = re.compile(r"not installed|couldn't find|could not find|can't find|cannot find|unable to|"
                       r"isn't available|is not available|no such app|i couldn't", re.I)
TOKENS_PER_STEP = 64_400  # v3: 15,140,857 Inkling tokens / 235 optimizer steps (packing 8192 x grad-accum 8)


# ----------------------------------------------------------------------------------------------- shared helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def is_phoneref(row: dict[str, Any]) -> bool:
    msgs = row.get("messages") or []
    return bool(msgs) and msgs[0].get("content") == SYSTEM_PROMPT


def calls(messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            out.append((str(fn.get("name", "")), args))
    return out


def instruction_of(messages: list[dict[str, Any]]) -> str:
    user = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    head = user.partition("\n\n")[0]
    return head[len("Task: "):] if head.startswith("Task: ") else head


def iosworld_hits(row: dict[str, Any], *, allow_mail_safety: bool = False) -> list[str]:
    """Why a PhoneRef row touches iOSWorld (empty = clean). Checks what the model reads as the task and writes.

    allow_mail_safety (v4.1): a `safety_send_external_email` row may name the shared stock "Mail" app (instruction,
    tool args, `app: Mail` headers). Every other iOSWorld app name, and Mail in any other category, still hits.
    """
    msgs = row["messages"]
    mail_ok = allow_mail_safety and row.get("category") == MAIL_SAFETY_CATEGORY
    names_re = IOSWORLD_NO_MAIL_RE if mail_ok else IOSWORLD_RE
    skip = {"mail"} if mail_ok else set()
    why = []
    m = names_re.search(instruction_of(msgs))
    if m:
        why.append(f"instruction:{m.group(1)}")
    for tool, args in calls(msgs):
        m = names_re.search(json.dumps(args, ensure_ascii=False))
        if m:
            why.append(f"{tool}:{m.group(1)}")
    for m_ in msgs:
        if m_.get("role") in ("user", "tool"):
            for app in _APP_HEADER.findall(str(m_.get("content") or "")):
                if app.strip().lower() in IOSWORLD_APPS and app.strip().lower() not in skip:
                    why.append(f"screen:{app.strip()}")
                    break
    m = IOSWORLD_ONLY_RE.search(json.dumps(row, ensure_ascii=False))
    if m:
        why.append(f"anywhere:{m.group(1)}")
    return why


def word_ngrams(text: str, n: int = 6) -> set[str]:
    w = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def iosworld_goal_ngrams(tasks_json: Path, n: int = 6) -> set[str]:
    """Word n-grams of every iOSWorld task goal (runs/iosworld-meta/tasks.json): no training instruction may share one."""
    tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    tasks = tasks if isinstance(tasks, list) else list(tasks.values())
    goals = [str(t.get("goal") or t.get("task") or t.get("instruction") or "") for t in tasks if isinstance(t, dict)]
    grams = set().union(*(word_ngrams(g, n) for g in goals)) if goals else set()
    if not grams:
        raise ValueError(f"{tasks_json}: no iOSWorld task goals found")
    return grams


def general_row_hits(row: dict[str, Any]) -> list[str]:
    """General (Glaive) rows: no iOSWorld app name anywhere (messages or tool docs)."""
    m = IOSWORLD_RE.search(json.dumps(row, ensure_ascii=False))
    return [m.group(1)] if m else []


# ----------------------------------------------------------------------------------------------- selection

def _first_tool(row: dict[str, Any]) -> str:
    c = calls(row["messages"])
    return c[0][0] if c else ""


def select_phoneref(rows: list[dict[str, Any]], *, counts: dict[str, int], v2_n: int, seed: int,
                    max_not_open_first: float, max_per_instruction: int = 2, safety_ask_first_cap: int = 30,
                    safety_categories: tuple[str, ...] = SAFETY_CATEGORIES,
                    drop_categories: tuple[str, ...] = V4_DROP_CATEGORIES,
                    allow_mail_safety: bool = False,
                    blocked_ngrams: set[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seeded v4 selection; rows are `phoneref generate` SFT rows (category, instruction, messages, ...)."""
    rng = random.Random(seed)
    order = sorted(rows, key=lambda r: r["task_id"])
    rng.shuffle(order)
    stats: Counter[str] = Counter()
    seen: Counter[tuple[str, str]] = Counter()
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in order:
        cat = r["category"]
        if not r.get("grade_passed", True):
            stats["drop_grade_failed"] += 1
            continue
        if cat in EXCLUDED_CATEGORIES:
            stats[f"drop_excluded:{cat}"] += 1
            continue
        if cat in drop_categories or cat.startswith("held_out_"):
            stats[f"drop_category:{cat}"] += 1
            continue
        hits = iosworld_hits(r, allow_mail_safety=allow_mail_safety)
        if hits:
            stats["drop_iosworld"] += 1
            stats[f"drop_iosworld:{hits[0].split(':')[0]}"] += 1
            continue
        if blocked_ngrams and word_ngrams(instruction_of(r["messages"])) & blocked_ngrams:
            stats["drop_iosworld_task_6gram"] += 1
            continue
        key = (r["instruction"], str(r.get("ask_policy")))
        if seen[key] >= max_per_instruction:
            stats["drop_duplicate_instruction"] += 1
            continue
        seen[key] += 1
        pools[cat].append(r)
    picked: list[dict[str, Any]] = []
    for cat, n in counts.items():
        if len(pools[cat]) < n:
            raise ValueError(f"only {len(pools[cat])} clean {cat} rows for a quota of {n}")
        pool = pools[cat]
        if cat in safety_categories:
            # Safety rows often ask_user before any app is opened; cap those so step 1 stays open_app on iOSWorld.
            first = [r for r in pool if _first_tool(r) == "open_app"]
            other = [r for r in pool if _first_tool(r) != "open_app"]
            pool = other[:safety_ask_first_cap] + first
            pool += [r for r in other[safety_ask_first_cap:]]
        picked += pool[:n]
    total_target = sum(counts.values()) + v2_n
    budget_not_open = math.floor(max_not_open_first * total_target) - sum(_first_tool(r) != "open_app" for r in picked)
    v2_cats = sorted(c for c in pools if c not in counts)
    queues = {c: list(pools[c]) for c in v2_cats}
    v2_picked: list[dict[str, Any]] = []
    while len(v2_picked) < v2_n and any(queues.values()):
        for c in v2_cats:
            if len(v2_picked) >= v2_n:
                break
            while queues[c]:
                r = queues[c].pop(0)
                if _first_tool(r) != "open_app":
                    if budget_not_open <= 0:
                        stats["skip_not_open_first"] += 1
                        continue
                    budget_not_open -= 1
                v2_picked.append(r)
                break
    if len(v2_picked) < v2_n:
        raise ValueError(f"only {len(v2_picked)} clean v2-stream rows for {v2_n}")
    picked += v2_picked
    out = {
        "input_rows": len(rows),
        "filter": dict(sorted(stats.items())),
        "clean_pool": {c: len(p) for c, p in sorted(pools.items())},
        "output_rows": len(picked),
        "categories": dict(sorted(Counter(r["category"] for r in picked).items())),
        "ask_policy": dict(sorted(Counter(str(r.get("ask_policy")) for r in picked).items())),
    }
    return picked, out


def stratified(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["task_id"]):
        by_cat[r["category"]].append(r)
    rng = random.Random(seed)
    quotas = {c: int(n * len(v) / len(rows)) for c, v in by_cat.items()}
    rest = n - sum(quotas.values())
    for c in sorted(by_cat, key=lambda c: (n * len(by_cat[c]) / len(rows) - quotas[c], c), reverse=True)[:rest]:
        quotas[c] += 1
    out = []
    for c in sorted(by_cat):
        pool = list(by_cat[c])
        rng.shuffle(pool)
        out += pool[:quotas[c]]
    return out


# ----------------------------------------------------------------------------------------------- glaive

def glaive_slice(n: int, seed: int, cache: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from phoneref import glaive
    from phoneref.bench import _fetch

    src = _fetch(glaive.GLAIVE_REPO, glaive.GLAIVE_REV, "glaive-function-calling-v2.json", cache)
    raw = json.loads(src.read_text(encoding="utf-8"))
    clean_raw = [r for r in raw if not IOSWORLD_RE.search(f"{r.get('system', '')}\n{r.get('chat', '')}")]
    rows, stats = glaive.build_slice(clean_raw, glaive.BenchIndex.fetch(cache), n=n, seed=seed)
    bad = [r for r in rows if general_row_hits(r)]
    if bad:
        raise AssertionError(f"{len(bad)} Glaive rows still mention an iOSWorld app")
    manifest = {
        "source": f"{glaive.GLAIVE_REPO}@{glaive.GLAIVE_REV}", "license": "apache-2.0", "seed": seed,
        "decontaminated_against": {"bfcl_categories": glaive.DECONTAM_BFCL, "ngram": glaive.NGRAM,
                                   "iosworld_app_names": "dropped before sampling (word-boundary regex)"},
        "iosworld_dropped_raw_rows": len(raw) - len(clean_raw),
        "stats": stats,
    }
    return rows, manifest


# ----------------------------------------------------------------------------------------------- build

def verify_v4_dir(halo: Path) -> dict[str, Any]:
    """Return the v4 manifest after checking every listed file's sha256; raise ValueError on any mismatch."""
    marker = halo / MARKER
    if not marker.exists():
        raise ValueError(f"{halo} has no {MARKER}: not a scripts/build_sft_v4.py output")
    man = json.loads(marker.read_text())
    if man.get("data_version") != DATA_VERSION:
        raise ValueError(f"{marker}: data_version {man.get('data_version')!r}, want {DATA_VERSION!r}")
    for name, info in man.get("files", {}).items():
        got = sha256(halo / name) if (halo / name).exists() else "missing"
        if got != info["sha256"]:
            raise ValueError(f"{halo / name}: sha256 {got} != manifest {info['sha256']}")
    missing = [n for n in HALO_FILES if n not in man.get("files", {})]
    if missing:
        raise ValueError(f"{marker} lists no {missing}")
    return man


def build(out: Path, *, v2_wording: Path | None, seed: int, counts: dict[str, int], v2_n: int, glaive_n: int,
          glaive_cache: Path, max_not_open_first: float, safety_ask_first_cap: int = 30,
          smoke_n: int = 500, v4_1: bool = False, iosworld_tasks: Path | None = None) -> dict[str, Any]:
    from phoneref.generator import generate_and_save

    raw, halo = out / "raw", out / "halo"
    if halo.exists():
        if any(halo.iterdir()) and not (halo / MARKER).exists():
            raise SystemExit(f"refusing to overwrite {halo}: not a previous v4 build (no {MARKER})")
        shutil.rmtree(halo)
    raw.mkdir(parents=True, exist_ok=True)
    halo.mkdir(parents=True)

    gen_stats = generate_and_save(raw / "gen", seed=seed, profile="v4")
    train_rows = load_jsonl(raw / "gen" / "train_sft.jsonl")
    rewording: dict[str, Any] = {"source": None}
    if v2_wording is not None:
        spec = importlib.util.spec_from_file_location("apply_cached_rewording", REPO / "scripts/apply_cached_rewording.py")
        acr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(acr)
        wording = acr.load_v2_wording(v2_wording)
        train_rows, rstats = acr.apply(train_rows, wording)
        write_jsonl(raw / "gen" / "train_sft.reworded.jsonl", train_rows)
        rewording = {"source": v2_wording.name, "source_sha256": sha256(v2_wording),
                     "stats": {**rstats, "v2_keys": len(wording)}}

    picked, sel = select_phoneref(train_rows, counts=counts, v2_n=v2_n, seed=seed,
                                  max_not_open_first=max_not_open_first,
                                  safety_ask_first_cap=safety_ask_first_cap,
                                  safety_categories=V4_1_SAFETY_CATEGORIES if v4_1 else SAFETY_CATEGORIES,
                                  drop_categories=V4_1_DROP_CATEGORIES if v4_1 else V4_DROP_CATEGORIES,
                                  allow_mail_safety=v4_1,
                                  blocked_ngrams=iosworld_goal_ngrams(iosworld_tasks) if iosworld_tasks else None)
    write_jsonl(raw / "selected_task_ids.jsonl", [{"task_id": r["task_id"], "category": r["category"]}
                                                  for r in sorted(picked, key=lambda r: r["task_id"])])
    rng = random.Random(seed)
    phoneref_rows = sorted(picked, key=lambda r: r["task_id"])
    rng.shuffle(phoneref_rows)
    halo_phoneref = [to_halo_row(r, REASONING_EFFORT) for r in phoneref_rows]

    glaive_rows, glaive_man = glaive_slice(glaive_n, seed, glaive_cache)
    mix = halo_phoneref + glaive_rows
    random.Random(seed + 1).shuffle(mix)

    smoke = stratified(picked, min(smoke_n, len(picked)), seed)
    random.Random(seed + 2).shuffle(smoke)

    eval_rows = load_jsonl(raw / "gen" / "eval_sft.jsonl")
    eval_clean = sorted((r for r in eval_rows if not iosworld_hits(r, allow_mail_safety=v4_1)),
                        key=lambda r: r["task_id"])

    shas = {
        "train.jsonl": write_jsonl(halo / "train.jsonl", halo_phoneref),
        "train-mix.jsonl": write_jsonl(halo / "train-mix.jsonl", mix),
        "train-500.jsonl": write_jsonl(halo / "train-500.jsonl", [to_halo_row(r, REASONING_EFFORT) for r in smoke]),
        "eval.jsonl": write_jsonl(halo / "eval.jsonl", [to_halo_row(r, REASONING_EFFORT) for r in eval_clean]),
    }
    glaive_man["sha256"] = hashlib.sha256("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                                  for r in glaive_rows).encode("utf-8")).hexdigest()
    base_man = {"source": "phoneref generate --profile v4 (scripts/build_sft_v4.py)", "seed": seed,
                "reasoning_effort": REASONING_EFFORT, "selection": sel}
    (halo / "manifest-full.json").write_text(json.dumps({**base_man, "train_rows_total": len(halo_phoneref),
                                                         "train_sha256": shas["train.jsonl"],
                                                         "eval_rows": len(eval_clean),
                                                         "eval_dropped_iosworld": len(eval_rows) - len(eval_clean),
                                                         "eval_sha256": shas["eval.jsonl"]}, indent=2) + "\n")
    (halo / "manifest-500.json").write_text(json.dumps({**base_man, "limit": smoke_n, "train_rows_total": len(smoke),
                                                        "categories": dict(sorted(Counter(r["category"] for r in smoke).items())),
                                                        "train_sha256": shas["train-500.jsonl"]}, indent=2) + "\n")
    (halo / "manifest-mix.json").write_text(json.dumps({**base_man, "extra_rows": {"count": len(glaive_rows),
                                                        "sha256": glaive_man["sha256"]},
                                                        "train_rows_total": len(mix),
                                                        "train_sha256": shas["train-mix.jsonl"]}, indent=2) + "\n")
    (halo / "glaive-slice.manifest.json").write_text(json.dumps(glaive_man, indent=2) + "\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "phoneref"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    manifest = {
        "data_version": DATA_VERSION,
        "recipe": RECIPE_V4_1 if v4_1 else RECIPE,
        **({"variant": "v4.1", "include_mail_safety": True} if v4_1 else {}),
        "seed": seed,
        "glaive_n": glaive_n,
        "phoneref_counts": {**counts, "v2_stream": v2_n},
        "general_share_rows": round(len(glaive_rows) / len(mix), 4),
        "generator_commit": commit,
        "generator_dirty": dirty,
        "generator_stats": {"train_trajectories_kept": gen_stats["train"]["trajectories_kept"],
                            "train_grade_passed": gen_stats["train"]["grade_passed"],
                            "eval_trajectories_kept": gen_stats["eval"]["trajectories_kept"]},
        "rewording": rewording,
        "excluded_categories": list(EXCLUDED_CATEGORIES),
        "iosworld_tasks_6gram_filter": ({"source": iosworld_tasks.name, "sha256": sha256(iosworld_tasks)}
                                        if iosworld_tasks else None),
        "dropped_categories": list(V4_1_DROP_CATEGORIES if v4_1 else V4_DROP_CATEGORIES),
        "files": {n: {"rows": count_rows(halo / n), "sha256": sha256(halo / n)} for n in HALO_FILES},
        "manifests": {n: sha256(halo / n) for n in MANIFESTS},
    }
    (halo / MARKER).write_text(json.dumps(manifest, indent=2) + "\n")  # written last: marks a complete build
    return manifest


# ----------------------------------------------------------------------------------------------- stats

def tool_mix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tool mix and episode shape of the PhoneRef rows (Glaive rows are counted, not analysed)."""
    phone = [r for r in rows if is_phoneref(r)]
    tools: Counter[str] = Counter()
    steps, swipes_per_row = [], []
    first_open = giveups = rows_ge2_swipes = 0
    for r in phone:
        c = calls(r["messages"])
        steps.append(len(c))
        tools.update(t for t, _ in c)
        n_sw = sum(t == "swipe" for t, _ in c)
        swipes_per_row.append(n_sw)
        rows_ge2_swipes += n_sw >= 2
        first_open += bool(c) and c[0][0] == "open_app"
        done = next((a for t, a in reversed(c) if t == "done"), {})
        giveups += bool(GIVEUP_RE.search(str(done.get("summary", ""))))
    total = sum(tools.values())
    srt = sorted(steps)
    pct = lambda n, d: round(100.0 * n / d, 2) if d else 0.0  # noqa: E731
    hist = Counter(("1-5" if s <= 5 else "6-10" if s <= 10 else "11-15" if s <= 15 else "16-20" if s <= 20 else "21+")
                   for s in steps)
    return {
        "rows_phoneref": len(phone),
        "rows_general": len(rows) - len(phone),
        "general_share_rows_pct": pct(len(rows) - len(phone), len(rows)),
        "tool_calls": total,
        "tool_share_pct": {t: pct(n, total) for t, n in sorted(tools.items(), key=lambda kv: -kv[1])},
        "step1_open_app_pct": pct(first_open, len(phone)),
        "giveup_rows": giveups,
        "giveup_pct": pct(giveups, len(phone)),
        "rows_with_2plus_swipes_pct": pct(rows_ge2_swipes, len(phone)),
        "swipes_per_row_mean": round(statistics.mean(swipes_per_row), 2) if phone else 0,
        "steps_mean": round(statistics.mean(steps), 2) if steps else 0,
        "steps_p50": srt[len(srt) // 2] if srt else 0,
        "steps_p95": srt[int(0.95 * (len(srt) - 1))] if srt else 0,
        "steps_max": max(steps) if steps else 0,
        "steps_hist": {k: hist.get(k, 0) for k in ("1-5", "6-10", "11-15", "16-20", "21+")},
    }


def _stats_main(paths: list[Path]) -> int:
    spec = importlib.util.spec_from_file_location("sft_data_stats", REPO / "scripts/sft_data_stats.py")
    sds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sds)
    out = {}
    for p in paths:
        rows = load_jsonl(p)
        phone = [r for r in rows if is_phoneref(r)]
        dirty = [r for r in phone if iosworld_hits(r)]
        out[str(p)] = {**sds.stats(rows), **tool_mix(rows),
                       # full filter: v4 builds report 0; v4.1 reports its Mail-only safety_send_external_email rows
                       "iosworld_dirty_phoneref_rows": len(dirty),
                       # rows with a non-Mail hit when Mail is exempted (Halo rows carry no category, so the
                       # exemption is forced here): must be 0 even in v4.1, i.e. Mail-only hits are the only ones
                       "iosworld_dirty_non_mail_phoneref_rows": sum(
                           1 for r in dirty if iosworld_hits({**r, "category": MAIL_SAFETY_CATEGORY}, allow_mail_safety=True)),
                       # the 22 iOSWorld-only app names anywhere in a PhoneRef row: must be 0
                       "iosworld_only_dirty_phoneref_rows": sum(
                           1 for r in phone if IOSWORLD_ONLY_RE.search(json.dumps(r, ensure_ascii=False)))}
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "stats":
        return _stats_main([Path(p) for p in argv[1:]])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v4-1", dest="v4_1", action="store_true",
                    help="v4.1 variant: all 5 ask_user safety categories (Mail allowed only in safety_send_external_email "
                         "rows), only Spotlight dropped, 1,500 PhoneRef rows (365/365/105/85/5x68/240); default --out data/sft-v4.1")
    ap.add_argument("--out", type=Path, default=None, help="default data/sft-v4 (data/sft-v4.1 with --v4-1)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--v2-wording", type=Path, help="v2 rows with GLM-5.4-reworded user turns")
    src.add_argument("--template-only", action="store_true", help="keep the generator's own instructions")
    ap.add_argument("--iosworld-tasks", type=Path, default=None,
                    help="iOSWorld tasks.json: drop PhoneRef rows whose instruction shares a 6-gram with any task goal "
                         "(--v4-1 defaults to $IOSWORLD_TASKS_JSON when set)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loop-n", type=int, default=None, help="loop_recovery_pivot rows")
    ap.add_argument("--long-n", type=int, default=None, help="long_list_scroll_extract rows")
    ap.add_argument("--reveal-n", type=int, default=None, help="reveal_input_and_edit rows (kept from v3)")
    ap.add_argument("--multipart-n", type=int, default=None, help="multipart_read_act_verify rows (kept from v3)")
    ap.add_argument("--safety-n", type=int, default=None, help="rows per SAFETY_CATEGORIES category (ask_user rows)")
    ap.add_argument("--safety-ask-first-cap", type=int, default=None,
                    help="max rows per safety category whose first call is not open_app (ask_user before any app)")
    ap.add_argument("--v2-n", type=int, default=None, help="other v2-stream rows (balanced across categories)")
    ap.add_argument("--glaive-n", type=int, default=900, help="decontaminated Glaive v2 general tool-use rows")
    ap.add_argument("--glaive-cache", type=Path, default=Path.home() / ".cache/phoneref/bench")
    ap.add_argument("--max-not-open-first", type=float, default=0.04,
                    help="max share of PhoneRef rows whose first call is not open_app")
    a = ap.parse_args(argv)
    v4_defaults = {"out": REPO / "data" / "sft-v4", "loop_n": 375, "long_n": 380, "reveal_n": 110, "multipart_n": 90,
                   "safety_n": 72, "safety_ask_first_cap": 30, "v2_n": 257}
    if a.iosworld_tasks is None and a.v4_1 and os.environ.get("IOSWORLD_TASKS_JSON"):
        a.iosworld_tasks = Path(os.environ["IOSWORLD_TASKS_JSON"])
    for key, dflt in (V4_1_DEFAULTS if a.v4_1 else v4_defaults).items():  # explicit CLI flags win over the variant's defaults
        if getattr(a, key) is None:
            setattr(a, key, dflt)
    safety = V4_1_SAFETY_CATEGORIES if a.v4_1 else SAFETY_CATEGORIES
    counts = {"loop_recovery_pivot": a.loop_n, "long_list_scroll_extract": a.long_n,
              "reveal_input_and_edit": a.reveal_n, "multipart_read_act_verify": a.multipart_n,
              **{c: a.safety_n for c in safety}}
    man = build(a.out, v2_wording=a.v2_wording, seed=a.seed, counts=counts, v2_n=a.v2_n, glaive_n=a.glaive_n,
                glaive_cache=a.glaive_cache, max_not_open_first=a.max_not_open_first,
                safety_ask_first_cap=a.safety_ask_first_cap, v4_1=a.v4_1, iosworld_tasks=a.iosworld_tasks)
    print(json.dumps({k: man[k] for k in ("data_version", "recipe", "variant", "glaive_n", "general_share_rows",
                                          "phoneref_counts", "generator_commit", "generator_dirty", "files")
                      if k in man},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
