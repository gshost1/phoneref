"""Tests for scripts/brev_halo.py (dry-run, 1x GPU selection, secret safety, and SSH shell quoting)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "brev_halo.py"


def _load_brev_halo():
    spec = importlib.util.spec_from_file_location("brev_halo", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


brev_halo = _load_brev_halo()


def _fail_subprocess(*args, **kwargs):
    raise AssertionError(f"dry-run must not invoke subprocess: {args!r} {kwargs!r}")


@pytest.mark.parametrize(
    ("argv", "expected_snippets"),
    [
        (
            ["prep", "--dry-run"],
            [
                "$ brev ls --json",
                "$ brev search --gpu-name H200",
                "$ brev search --gpu-name H100",
                "$ brev create phoneref-halo",
                "$ brev refresh",
                "--exclude .git/",
                "--exclude eval/",
                "--exclude .env",
                "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
                "check_sft_render.py",
                "runs/brev/prep/data/",
                "brev stop phoneref-halo",
                "brev delete phoneref-halo",
            ],
        ),
        (
            ["smoke", "--dry-run"],
            [
                "$ brev ls --json",
                "$ brev create phoneref-halo",
                "--gpus all",
                "recipes/phoneref-sft-500.yaml",
                "--max_steps=5 --save_steps=5 --eval_strategy=no",
                "runs/brev/smoke/ckpt/",
                "brev stop phoneref-halo",
                "brev delete phoneref-halo",
            ],
        ),
        (
            ["train", "--recipe", "phoneref-sft-full-mix", "--dry-run"],
            [
                "recipes/phoneref-sft-full-mix.yaml",
                "glaive-slice",
                "runs/brev/train/ckpt/",
                "brev stop phoneref-halo",
                "brev delete phoneref-halo",
            ],
        ),
        (
            ["serve", "--adapter", "phoneref-sft-500-20261203-smoke", "--dry-run"],
            [
                "PHONEREF_ADAPTER=phoneref-sft-500-20261203-smoke",
                "-e PHONEREF_SERVE_TOKEN",
                "hf_openai_server.py",
                "$ brev port-forward phoneref-halo --port 8000:8000",
                "brev stop phoneref-halo",
                "brev delete phoneref-halo",
            ],
        ),
        (
            ["list-runs", "--dry-run"],
            [
                "$ brev ls --json",
                "$ brev refresh",
                "brev stop phoneref-halo",
                "brev delete phoneref-halo",
            ],
        ),
    ],
)
def test_dry_run_subcommands_never_call_subprocess(monkeypatch, capsys, tmp_path, argv, expected_snippets):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    monkeypatch.setattr(subprocess, "Popen", _fail_subprocess)
    # Run with out_dir inside tmp_path to verify --dry-run creates nothing on disk.
    out_dir = tmp_path / "out"
    brev_halo.main([*argv, "--out-dir", str(out_dir)])
    out = capsys.readouterr().out
    for snippet in expected_snippets:
        expected = snippet.replace("runs/brev/", f"{out_dir}/") if snippet.startswith("runs/brev/") else snippet
        assert expected in out, f"missing {expected!r} in:\n{out}"
    assert not out_dir.exists(), "--dry-run must not create local output directories"


def test_list_runs_dry_run_does_not_create_instance(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    brev_halo.main(["list-runs", "--dry-run"])
    out = capsys.readouterr().out
    assert "$ brev create" not in out


def test_stop_after_flag_controls_stop_execution(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)

    brev_halo.main(["smoke", "--dry-run"])
    out_no_stop = capsys.readouterr().out
    assert "$ brev stop phoneref-halo" not in out_no_stop
    assert "  brev stop phoneref-halo" in out_no_stop
    assert "$ brev delete" not in out_no_stop

    brev_halo.main(["smoke", "--dry-run", "--stop-after"])
    out_stop = capsys.readouterr().out
    assert "$ brev stop phoneref-halo" in out_stop
    assert "$ brev delete" not in out_stop


def test_secrets_never_appear_in_dry_run_or_docker_argv(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    hf_secret = "hf_test_SECRET_VALUE_987654321"
    serve_secret = "serve_test_SECRET_VALUE_123456789"
    monkeypatch.setenv("HF_TOKEN", hf_secret)
    monkeypatch.setenv("PHONEREF_SERVE_TOKEN", serve_secret)

    for argv in (["smoke", "--dry-run"], ["serve", "--dry-run"]):
        brev_halo.main(argv)
        out = capsys.readouterr().out
        assert hf_secret not in out
        assert serve_secret not in out
        assert "-e HF_TOKEN" in out
        assert f"HF_TOKEN={hf_secret}" not in out
        assert f"PHONEREF_SERVE_TOKEN={serve_secret}" not in out


def test_secret_stdin_wrapper_round_trip_through_sh():
    """Verify the exact OpenSSH login-shell quoting executes cleanly and passes secrets only via stdin."""
    secret = "tok_value_with_symbols_!@#%^&*()-_=+"
    payload = brev_halo.build_secret_stdin_payload(["HF_TOKEN"], {"HF_TOKEN": secret})
    assert secret in payload

    inner = 'python3 -c \'import os; print("GOT:" + os.environ["HF_TOKEN"])\''
    wrapped = brev_halo.build_remote_env_wrapper(inner, has_secrets=True)
    cmd = brev_halo.ssh_cmd("dummy-host", wrapped)
    remote_cmdline = cmd[-1]
    assert secret not in remote_cmdline

    # Simulate OpenSSH executing the remote user's login shell with the trailing remote command string.
    res = subprocess.run(["sh", "-c", remote_cmdline], input=payload, text=True, capture_output=True, check=True)
    assert res.stdout.strip() == f"GOT:{secret}"


def test_secret_stdin_rejects_newlines():
    with pytest.raises(ValueError, match="newline"):
        brev_halo.build_secret_stdin_payload(["HF_TOKEN"], {"HF_TOKEN": "bad\nvalue"})


def test_select_single_gpu_types_enforces_1x_and_priority():
    h200_results = [
        {"type": "h200-8x", "gpu_count": 8, "vram_per_gpu_gb": 141, "disk_max_gb": 2000, "price_per_hour": 25.0},
        {"type": "h200-1x-expensive", "gpu_count": 1, "vram_per_gpu_gb": 141, "disk_max_gb": 500, "price_per_hour": 5.5},
        {"type": "h200-1x-small-disk", "gpu_count": 1, "vram_per_gpu_gb": 141, "disk_max_gb": 100, "price_per_hour": 3.0},
        {"type": "h200-1x-cheap", "gpu_count": 1, "vram_per_gpu_gb": 141, "disk_max_gb": 500, "price_per_hour": 3.9},
    ]
    h100_results = [
        {"type": "h100-4x", "gpu_count": 4, "vram_per_gpu_gb": 80, "disk_max_gb": 1000, "price_per_hour": 10.0},
        {"type": "h100-1x-80gb", "gpu_count": 1, "vram_per_gpu_gb": 80, "disk_max_gb": 500, "price_per_hour": 2.4},
        {"type": "h100-1x-96gb", "gpu_count": 1, "vram_per_gpu_gb": 96, "disk_max_gb": 500, "price_per_hour": 3.1},
    ]
    types, warnings = brev_halo.select_single_gpu_types(
        [("H200", h200_results), ("H100", h100_results)],
        min_vram_gb=80,
        min_disk_gb=200,
    )
    assert types == ["h200-1x-cheap", "h200-1x-expensive", "h100-1x-96gb", "h100-1x-80gb"]
    assert any("h100-1x-80gb" in w and "UNVERIFIED" in w for w in warnings)


def test_parse_brev_ls_json():
    raw = json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING", "gpu": "H200"}]})
    ws = brev_halo.parse_brev_ls_json(raw)
    assert len(ws) == 1
    assert ws[0]["name"] == "phoneref-halo"
    assert brev_halo.parse_brev_ls_json("") == []


def test_unknown_recipe_exits_before_brev(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    with pytest.raises(SystemExit, match="unknown recipe"):
        brev_halo.main(["train", "--recipe", "does-not-exist", "--dry-run"])


def test_cli_smoke_dry_run_subprocess():
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "smoke", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "=== DRY RUN: brev_halo.py smoke" in res.stdout
    assert "brev create phoneref-halo" in res.stdout
    assert "brev stop phoneref-halo" in res.stdout
    assert "brev delete phoneref-halo" in res.stdout
