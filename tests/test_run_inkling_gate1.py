"""Offline checks for scripts/run_inkling_gate1.py (nothing is submitted)."""
import importlib.util
from pathlib import Path

import pytest

_S = importlib.util.spec_from_file_location("run_inkling_gate1", Path(__file__).resolve().parents[1] / "scripts" / "run_inkling_gate1.py")
g = importlib.util.module_from_spec(_S)
_S.loader.exec_module(g)


def test_job_command_pins_flavor_timeout_and_private_models():
    for variant, repo in g.VARIANTS.items():
        cmd = g.build_job_command(variant)
        assert cmd[cmd.index("--flavor") + 1] == "rtx-pro-6000"
        assert cmd[cmd.index("--timeout") + 1] == "30m"
        assert f"GATE1_MODEL_REPO={repo}" in cmd and repo.startswith("Sberm/")
        assert "HF_TOKEN" in cmd and not any("hf_" in c for c in cmd)  # secret is passed by name only


def test_timeout_over_30m_refused():
    with pytest.raises(SystemExit):
        g.build_job_command("v3-100", timeout="45m")
    with pytest.raises(SystemExit):
        g.build_job_command("nope")


def test_stage_files_exist_and_are_only_source():
    files = g.stage_files()
    assert all(src.exists() for src, _ in files)
    assert all(rel.startswith(("phoneref/", "scripts/", "data/real_ios/traces/")) or rel == "pyproject.toml" for _, rel in files)
