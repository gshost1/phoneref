"""scripts/eval_all.sh --dry-run prints the full command list and executes nothing."""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_all.sh"


def _dry_run(tmp: str, **env: str) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items()
            if k not in {"BASE_URL", "MODEL", "CONCURRENCY", "REASONING_EFFORT", "EXTRA_BODY", "SKIP",
                         "ANDROID_CONTROL", "BENCH_LIMIT", "OUT_DIR"}}
    base.update({"OUT_DIR": tmp, **env})
    return subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=ROOT, env=base,
                          capture_output=True, text=True, timeout=60)


@unittest.skipUnless(shutil.which("bash"), "bash required")
class EvalAllDryRun(unittest.TestCase):
    def test_command_list(self) -> None:
        out_dir = str(ROOT / "eval" / "dry-run-test-out")
        r = _dry_run(out_dir, BASE_URL="http://h:1/v1", MODEL="m")
        self.assertEqual(r.returncode, 0, r.stderr)
        cmds = [ln[2:] for ln in r.stdout.splitlines() if ln.startswith("+ ")]
        self.assertEqual(len(cmds), 7, r.stdout)
        joined = "\n".join(cmds)
        self.assertIn("-m phoneref.bench bfcl", cmds[0])
        self.assertIn("-m phoneref.bench ifeval", cmds[1])
        self.assertIn("-m phoneref.eval_runner", cmds[2])
        self.assertIn("--seeds 101,202,303 --fresh-seed 7", cmds[2])
        self.assertIn("--policy openai --base-url http://h:1/v1 --model m", cmds[2])
        self.assertIn("--bfcl", cmds[2])
        self.assertIn("--ifeval", cmds[2])
        self.assertIn("--seeds 101 --fresh-seed 20261213", cmds[3])
        self.assertIn("scripts/replay_eval_traces.py", cmds[4])
        self.assertEqual(cmds[5], "regrade_check")
        self.assertIn("scripts/replay_real_ios_traces.py --traces data/real_ios/traces --base-url http://h:1/v1 --model m", cmds[6])
        self.assertIn(f"--out {out_dir}/real_ios.json", cmds[6])
        self.assertNotIn("STUB", r.stdout)
        self.assertNotIn("--concurrency", joined)
        self.assertFalse(Path(out_dir).exists(), "dry run must not create the output dir")

    def test_concurrency_and_skip(self) -> None:
        r = _dry_run("/nonexistent-out", BASE_URL="http://h/v1", MODEL="m", CONCURRENCY="4",
                     SKIP="bfcl,ifeval,regrade,real_ios")
        self.assertEqual(r.returncode, 0, r.stderr)
        cmds = [ln for ln in r.stdout.splitlines() if ln.startswith("+ ")]
        self.assertEqual(len(cmds), 2, r.stdout)
        self.assertTrue(all("--concurrency 4" in c for c in cmds), cmds)
        self.assertNotIn("--bfcl", cmds[0])  # no bench step ran, so no stale regression file

    def test_real_ios_step_gets_concurrency_and_extra_body(self) -> None:
        r = _dry_run("/nonexistent-out", BASE_URL="http://h/v1", MODEL="m", CONCURRENCY="6", EXTRA_BODY='{"top_p": 1}',
                     SKIP="bfcl,ifeval,regrade,phoneref_seeds,phoneref_unseen")
        self.assertEqual(r.returncode, 0, r.stderr)
        cmds = [ln for ln in r.stdout.splitlines() if ln.startswith("+ ")]
        self.assertEqual(len(cmds), 1, r.stdout)
        self.assertIn("--concurrency 6", cmds[0])
        self.assertIn("--extra-body", cmds[0])

    def test_relative_paths_resolve_against_caller(self) -> None:
        r = _dry_run("rel-out", BASE_URL="http://h/v1", MODEL="m", ANDROID_CONTROL="ac.jsonl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"--out {ROOT}/rel-out/phoneref_seeds.json", r.stdout)  # test cwd is ROOT
        self.assertIn(f"--android-control {ROOT}/ac.jsonl", r.stdout)

    def test_requires_endpoint_without_dry_run(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in {"BASE_URL", "MODEL"}}
        r = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("BASE_URL and MODEL are required", r.stderr)


class SubmissionDraft(unittest.TestCase):
    def test_submission_yaml_has_required_fields(self) -> None:
        yaml = __import__("pytest").importorskip("yaml")
        d = yaml.safe_load((ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
        self.assertEqual(d["track"], "ft-inkling")
        self.assertIn("partner_tracks", d)
        for key in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "generated_with",
                    "eval_command", "eval_data", "post"):
            self.assertIn(key, d["finetune"], key)
        self.assertIn("writeup", d)
        self.assertIs(d["final_review"], False)  # flipped by hand on the last pushed commit
        self.assertTrue((ROOT / d["finetune"]["recipe"]).is_file())
        self.assertIn("eval_all.sh", d["finetune"]["eval_command"])

    def test_submission_md_has_template_sections(self) -> None:
        # Sections of whitecircle/halo's competition/SUBMISSION.md (schema 1); platforms live in submission.yaml `partner`.
        text = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
        for heading in ("## Track", "## What changed and why", "## Result", "## How to reproduce",
                        "## What it builds on", "## Limits", "## Acknowledgment"):
            self.assertIn(heading, text, heading)


if __name__ == "__main__":
    unittest.main()
