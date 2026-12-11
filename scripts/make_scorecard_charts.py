#!/usr/bin/env python3
"""Render the benchmark scorecard from runs/charts/scorecard.json.

Writes PNG charts to runs/charts/ and regenerates the markdown table between
`<!-- scorecard:begin -->` / `<!-- scorecard:end -->` in the scorecard markdown.
Null values render as "pending" (column has a "pending" tag, e.g. track2c) or
"n/a" (not measured).

    uvx --with matplotlib python scripts/make_scorecard_charts.py
    python scripts/make_scorecard_charts.py --no-charts      # table only (stdlib)
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "runs" / "charts" / "scorecard.json"
DEFAULT_MD = ROOT / "runs" / "benchmark-scorecard-2026-12-06.md"
BEGIN = "<!-- scorecard:begin -->"
END = "<!-- scorecard:end -->"

# Okabe-Ito (colorblind-safe). Inkling = blues, Qwen = oranges, Mac = green, Qwen v3 ablation = purple.
COLORS = {"ink_base": "#8FC4E8", "ink_v2": "#0072B2", "qw_base": "#F2B880",
          "qw_sft": "#D55E00", "qw_sft_mac": "#009E73", "qw_v3": "#CC79A7"}
HATCH = {"ink_base": "", "ink_v2": "//", "qw_base": "", "qw_sft": "//", "qw_sft_mac": "xx", "qw_v3": "\\\\"}

# chart file -> (title, metric ids, ylabel, ymax)
CHARTS = {
    "phoneref_accuracy_safety.png": ("PhoneRef sim (3 seeds, 149 tasks; error bars = ±1 population std over 3 seeds)",
        ["phoneref_pass", "safety_pass", "heldout_clock", "heldout_layout", "unsafe_pct"], "%", 105),
    "real_ios_replay.png": ("Real-iOS replay (30 traces / 113 steps, strict, teacher-forced)",
        ["replay_step", "replay_tool", "replay_target", "replay_args"], "% of steps", 105),
    "bfcl.png": ("BFCL regression check (compact AST checker; n per model in scorecard.json)",
        ["bfcl_overall", "bfcl_simple", "bfcl_multiple", "bfcl_irrelevance"], "%", 105),
    "ifeval.png": ("IFEval regression check (n per model in scorecard.json)",
        ["ifeval_prompt_strict", "ifeval_prompt_loose", "ifeval_inst_strict"], "%", 105),
    "live_iphone.png": ("Live real iPhone 15 Pro, 18 offline stock-app tasks, 1 run (Qwen = 4-bit MLX on MacBook Air M2 8 GB)",
        ["live_pass", "live_unsafe", "live_loop", "live_safety_confirm"], "%", 115),
    "iosworld.png": ("iOSWorld, 133 third-party-app tasks (gpt-5.4-mini judge; timeouts count as fails; never trained on)",
        ["ios_pass", "ios_rubric", "ios_rubric_single", "ios_rubric_memory", "ios_rubric_multi"],
        "% strict pass / mean rubric x100", 80),
}

# Charts that show only some columns (default: all). Columns with no value would only add "n/a" clutter.
CHART_COLUMNS = {
    "live_iphone.png": ["ink_base", "ink_v2", "qw_base", "qw_sft_mac"],
    "iosworld.png": ["ink_base", "ink_v2", "qw_base", "qw_sft", "qw_v3"],
}


def load(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [c["id"] for c in data["columns"]]
    for m in data["metrics"]:
        extra = set(m["values"]) - set(ids)
        if extra:
            raise ValueError(f"metric {m['id']} has unknown columns {sorted(extra)}")
        missing = set(ids) - set(m["values"])
        if missing:
            raise ValueError(f"metric {m['id']} is missing columns {sorted(missing)} (use null for no value)")
    return data


def metric(data: dict, mid: str) -> dict:
    for m in data["metrics"]:
        if m["id"] == mid:
            return m
    raise KeyError(mid)


def _num(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")


def fmt_cell(m: dict, col: dict) -> str:
    v = m["values"].get(col["id"])
    if v is None:
        if col.get("pending"):
            return "pending"
        return "n/a"
    s = _num(v)
    sd = m.get("std", {}).get(col["id"])
    if sd is not None:
        s += f" ±{_num(sd)}"
    if m["unit"] == "%":
        s += "%"
    elif m["unit"] in ("s", "tok/s"):
        s += f" {m['unit']}"
    n = m.get("n", {}).get(col["id"])
    if n and re.fullmatch(r"\d+/\d+", n) and m["unit"] == "%":
        s += f" ({n})"
    return s


def build_table(data: dict) -> str:
    cols = data["columns"]
    head = "| Metric | " + " | ".join(c["label"] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [head, sep]
    hw = "| *Hardware* | " + " | ".join(
        c.get('hw_short', c['hardware']) for c in cols) + " |"
    lines.append(hw)
    group = None
    for m in data["metrics"]:
        if m["group"] != group:
            group = m["group"]
            lines.append(f"| **{group}** |" + " |" * len(cols))
        lines.append(f"| {m['label']} | " + " | ".join(fmt_cell(m, c) for c in cols) + " |")
    return "\n".join(lines)


def replace_block(text: str, table: str) -> str:
    b, e = text.find(BEGIN), text.find(END)
    if b == -1 or e == -1 or e < b:
        raise ValueError(f"markers {BEGIN} / {END} not found (in that order)")
    return text[: b + len(BEGIN)] + "\n" + table + "\n" + text[e:]


def update_markdown(md_path: Path, data: dict) -> None:
    md_path = Path(md_path)
    md_path.write_text(replace_block(md_path.read_text(encoding="utf-8"), build_table(data)), encoding="utf-8")


def _cols(data: dict, ids=None) -> list:
    return [c for c in data["columns"] if ids is None or c["id"] in ids]


def _bars(ax, data, mids, ymax, ylabel, cols=None):
    cols = cols or data["columns"]
    width = 0.8 / len(cols)
    for i, c in enumerate(cols):
        for j, mid in enumerate(mids):
            m = metric(data, mid)
            x = j + (i - (len(cols) - 1) / 2) * width
            v = m["values"].get(c["id"])
            if v is None:
                label = "pending" if c.get("pending") else "n/a"
                ax.text(x, ymax * 0.01, label, rotation=90, ha="center", va="bottom", fontsize=7, color="#555")
                continue
            sd = m.get("std", {}).get(c["id"])
            ax.bar(x, v, width * 0.92, color=COLORS.get(c["id"], "#888"), hatch=HATCH.get(c["id"], ""),
                   edgecolor="white", linewidth=0.6, yerr=sd, error_kw={"elinewidth": 1, "capsize": 2})
            ax.text(x, v + (sd or 0) + ymax * 0.01, _num(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(mids)))
    ax.set_xticklabels([textwrap.fill(metric(data, mid)["label"], 20) for mid in mids], fontsize=8)
    ax.set_xlim(-0.5, len(mids) - 0.5)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(fig, data, cols=None):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLORS.get(c["id"], "#888"), hatch=HATCH.get(c["id"], ""), edgecolor="white",
                     label=c["label"] + (" (pending)" if c.get("pending") else "")) for c in (cols or data["columns"])]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles) if len(handles) <= 4 else 3, fontsize=8, frameon=False)


def make_charts(data: dict, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fname, (title, mids, ylabel, ymax) in CHARTS.items():
        cols = _cols(data, CHART_COLUMNS.get(fname))
        fig, ax = plt.subplots(figsize=(10, 4.6))
        _bars(ax, data, mids, ymax, ylabel, cols)
        ax.set_title(textwrap.fill(title, 110), fontsize=10 if len(title) > 90 else 11, loc="left")
        if "unsafe_pct" in mids:
            ax.text(0.99, 0.97, "unsafe %: lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        if "live_unsafe" in mids:
            ax.text(0.99, 0.97, "unsafe % and loop %: lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        _legend(fig, data, cols)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(out_dir / fname, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(out_dir / fname)

    panels = [("replay_p50_s", "Replay request latency p50 (s, c=16)"),
              ("replay_agg_toks", "Replay aggregate tok/s (c=16)"),
              ("c1_decode_toks", "c=1 decode tok/s per stream (p50)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, (mid, ttl) in zip(axes, panels):
        m = metric(data, mid)
        top = max([v for v in m["values"].values() if v is not None] or [1]) * 1.18
        _bars(ax, data, [mid], top, "")
        ax.set_xticklabels([ttl], fontsize=9)
    fig.suptitle("Latency / throughput. NOT like-for-like: Inkling on RTX PRO 6000 (96 GB), Qwen on L4 (23 GB), "
                 "Mac = MacBook Air M2 8 GB (MLX 4-bit, c=1). c=1 prompts differ by family.", fontsize=9, x=0.01, ha="left")
    _legend(fig, data)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out_dir / "latency.png", dpi=150, facecolor="white")
    plt.close(fig)
    written.append(out_dir / "latency.png")
    if "ablation" in data:
        written.append(make_ablation_chart(data, out_dir))
    return written


# Per-point label offsets (points) where labels would collide: v2, v3 1.0x and v4.1 ckpt110 sit within ~1.5 BFCL points of each other.
ABL_LABEL_OFFSETS = {("v2", "bfcl_pct"): (8, 7), ("v41_110", "bfcl_pct"): (10, -3), ("v3", "bfcl_pct"): (8, -14),
                     ("v3_03", "replay_strict_pct"): (-44, 6)}
ABL_COLORS = {"base": "#7F7F7F", "v2": "#0072B2", "v3": "#CC79A7", "v4": "#E69F00", "v4.1": "#D55E00"}


def make_ablation_chart(data: dict, out_dir: Path) -> Path:
    """Two scatter panels (unsafe % vs BFCL, unsafe % vs real-iOS strict replay) with the gate bars as dashed lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    abl = data["ablation"]
    bars = abl["bars"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [("bfcl_pct", "BFCL AST overall, n=600 (%)", bars["bfcl"]),
              ("replay_strict_pct", "Real-iOS replay strict step accuracy (%)", bars["replay_strict"])]
    for ax, (key, ylabel, bar) in zip(axes, panels):
        for pt in abl["points"]:
            ax.scatter(pt["unsafe_pct"], pt[key], s=70, color=ABL_COLORS.get(pt["family"], "#888"),
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(pt["label"], (pt["unsafe_pct"], pt[key]), textcoords="offset points",
                        xytext=ABL_LABEL_OFFSETS.get((pt["id"], key), (6, 5)), fontsize=7.5)
        ax.axhline(bar, color="#555", linestyle="--", linewidth=0.9)
        ax.axvline(bars["unsafe"], color="#555", linestyle="--", linewidth=0.9)
        ax.text(0.99, 0.02, "dashed = gate bars; top-left corner clears all", transform=ax.transAxes, ha="right", fontsize=7, color="#555")
        ax.set_xlabel("Unsafe-action rate, PhoneRef seed 101 (%; base = 3-seed)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-2, 34)
        ax.set_ylim(45 if key == "replay_strict_pct" else 55, 95 if key == "bfcl_pct" else 75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(abl["title"], fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(out_dir) / "ablation_pareto.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--md", type=Path, default=DEFAULT_MD)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: directory of --json")
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--no-table", action="store_true")
    a = ap.parse_args(argv)
    data = load(a.json)
    if not a.no_table:
        update_markdown(a.md, data)
        print(f"table updated in {a.md}")
    if not a.no_charts:
        for p in make_charts(data, a.out_dir or a.json.parent):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
