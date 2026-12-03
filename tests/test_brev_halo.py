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
                "$ brev search --gpu-name H200 --min-vram 96",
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
    assert any("h100-1x-80gb" in w and "out of memory" in w for w in warnings)

    # The default floor drops every 80 GB card: Inkling-2-Mini's packed 8,192-token blocks peak near 85 GiB.
    types, _ = brev_halo.select_single_gpu_types([("H200", h200_results), ("H100", h100_results)], min_disk_gb=200)
    assert types == ["h200-1x-cheap", "h200-1x-expensive", "h100-1x-96gb"]
    assert brev_halo.DEFAULT_GPUS == "H200" and brev_halo.DEFAULT_MIN_VRAM_GB >= 96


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


# ---------------------------------------------------------------------------
# Code-review fix tests (mocked subprocess; never invokes real brev/ssh/rsync)
# ---------------------------------------------------------------------------


def _patch_bins_and_sleep(monkeypatch):
    monkeypatch.setattr(brev_halo.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(brev_halo.time, "sleep", lambda _secs: None)


def _ok(cmd, stdout=""):
    return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


# Finding 1 & 10: --stop-after runs in finally on failure, never stops/prints teardown if create fails


def test_stop_after_stops_instance_on_training_failure(monkeypatch, tmp_path):
    _patch_bins_and_sleep(monkeypatch)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "STATE:$STATE" in cmd[-1]:
            return _ok(cmd, "STATE:exited 1\nboom line\n")
        if cmd[0] == "ssh" and "docker logs" in cmd[-1]:
            return _ok(cmd, "traceback: OOM\n")
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        brev_halo.main(["smoke", "--stop-after", "--out-dir", str(tmp_path / "out")])

    assert ["brev", "stop", "phoneref-halo"] in seen_cmds


def test_stop_after_stops_instance_on_serve_failure(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    monkeypatch.setenv("PHONEREF_SERVE_TOKEN", "0123456789abcdef_secret")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "STATE:$STATE" in cmd[-1]:
            return _ok(cmd, "STATE:exited 137\n")
        if cmd[0] == "ssh" and "logs --tail" in cmd[-1]:
            return _ok(cmd, "Killed (OOM)\n")
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exited before becoming ready"):
        brev_halo.main(["serve", "--stop-after"])

    assert ["brev", "stop", "phoneref-halo"] in seen_cmds
    assert not any(c[:2] == ["brev", "port-forward"] for c in seen_cmds)


def test_no_stop_or_teardown_when_create_fails(monkeypatch, capsys, tmp_path):
    _patch_bins_and_sleep(monkeypatch)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": []}))
        if cmd[:2] == ["brev", "create"]:
            raise subprocess.CalledProcessError(1, cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        brev_halo.main(
            ["smoke", "--instance-type", "h200-1x", "--stop-after", "--out-dir", str(tmp_path / "out")]
        )

    out = capsys.readouterr().out
    assert ["brev", "stop", "phoneref-halo"] not in seen_cmds
    assert "Brev teardown commands" not in out
    assert "brev delete phoneref-halo" not in out


# Finding 2: detached run, SSH keepalives, reconnect on transient SSH failure, pull/stop on disconnect, status/pull


def test_ssh_cmd_includes_keepalive_options():
    cmd = brev_halo.ssh_cmd("phoneref-halo", "echo hi")
    assert "ServerAliveInterval=30" in cmd
    assert "ServerAliveCountMax=10" in cmd


def test_detached_poll_reconnects_on_transient_ssh_failure(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    responses = iter(
        [
            subprocess.CalledProcessError(255, ["ssh"]),
            subprocess.CalledProcessError(255, ["ssh"]),
            _ok(["ssh"], "STATE:running 0\nstep 1/5\n"),
            _ok(["ssh"], "STATE:exited 0\ndone\n"),
        ]
    )

    def fake_run(cmd, **kwargs):
        nxt = next(responses)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = brev_halo.poll_detached_container("phoneref-halo", "run-123", poll_interval=0.0, max_ssh_failures=5)
    assert rc == 0


def test_polling_disconnect_still_attempts_pull_and_stop_after(monkeypatch, tmp_path):
    _patch_bins_and_sleep(monkeypatch)
    monkeypatch.setattr(brev_halo, "DEFAULT_MAX_SSH_FAILURES", 2)
    monkeypatch.setattr(brev_halo, "DEFAULT_CONTAINER_POLL_INTERVAL", 0.0)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "STATE:$STATE" in cmd[-1]:
            raise subprocess.CalledProcessError(255, cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ConnectionError, match="lost SSH connection"):
        brev_halo.main(["smoke", "--stop-after", "--out-dir", str(tmp_path / "out")])

    assert any(c[0] == "rsync" and ".meta.json" in " ".join(c) for c in seen_cmds)
    assert ["brev", "stop", "phoneref-halo"] in seen_cmds


def test_status_and_pull_dry_run_never_create_instance(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    out_dir = tmp_path / "out"
    for argv in (
        ["status", "--run", "my-run-1", "--follow", "--dry-run", "--out-dir", str(out_dir)],
        ["pull", "--run", "my-run-1", "--dry-run", "--out-dir", str(out_dir)],
    ):
        brev_halo.main(argv)
        out = capsys.readouterr().out
        assert "$ brev ls --json" in out
        assert "$ brev refresh" in out
        assert "$ brev create" not in out
    assert not out_dir.exists()


# Finding 3: container meta.json drives pull hash/paths; manifest pull failure doesn't fail step


def test_pull_uses_container_meta_hash_and_paths(monkeypatch, tmp_path):
    _patch_bins_and_sleep(monkeypatch)
    seen_rsyncs: list[list[str]] = []
    remote_hash = "deadbeef12345678"

    def fake_run(cmd, **kwargs):
        if cmd[0] == "rsync":
            seen_rsyncs.append(list(cmd))
            if any(arg.endswith(".meta.json") for arg in cmd):
                dest_dir = Path(cmd[-1])
                dest_dir.mkdir(parents=True, exist_ok=True)
                (dest_dir / "run-meta-test.meta.json").write_text(
                    json.dumps(
                        {
                            "run_name": "run-meta-test",
                            "step": "train",
                            "data_hash": remote_hash,
                            "data_rel": f"data/{remote_hash}/halo",
                            "log_rel": "logs/run-meta-test.log",
                            "ckpt_rel": "ckpt/run-meta-test",
                        }
                    )
                )
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    meta = brev_halo.pull_run_artifacts(
        "phoneref-halo",
        "/home/ubuntu/workspace/phoneref-state/runs",
        tmp_path / "out",
        "train",
        "localhash00000000",
        "run-meta-test",
        dry_run=False,
    )
    assert meta["data_hash"] == remote_hash
    manifest_cmds = [c for c in seen_rsyncs if "--include=*.json" in c]
    assert len(manifest_cmds) == 1
    assert f"data/{remote_hash}/halo/" in " ".join(manifest_cmds[0])
    assert "localhash00000000" not in " ".join(manifest_cmds[0])


def test_manifest_pull_failure_does_not_fail_step_after_training_succeeds(monkeypatch, capsys, tmp_path):
    _patch_bins_and_sleep(monkeypatch)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "STATE:$STATE" in cmd[-1]:
            return _ok(cmd, "STATE:exited 0\n")
        if cmd[0] == "rsync" and (any(a.endswith(".meta.json") for a in cmd) or "--include=*.json" in cmd):
            raise subprocess.CalledProcessError(23, cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    brev_halo.main(["smoke", "--out-dir", str(tmp_path / "out")])

    err = capsys.readouterr().err
    assert "warning:" in err
    assert any(c[0] == "rsync" and "/ckpt/" in " ".join(c) for c in seen_cmds)


# Finding 4: brev search --json dict wrapper unwrapping + loud schema-mismatch warning


def test_parse_brev_search_json_unwraps_dict_wrapper():
    wrapped = json.dumps(
        {
            "results": [
                {"type": "h200-1x", "gpu_count": 1, "vram_per_gpu_gb": 141, "disk_max_gb": 500, "price_per_hour": 3.8},
                {"type": "h200-8x", "gpu_count": 8, "vram_per_gpu_gb": 141, "disk_max_gb": 2000, "price_per_hour": 24.0},
            ]
        }
    )
    items = brev_halo.parse_brev_search_json(wrapped)
    assert len(items) == 2
    types, warnings = brev_halo.select_single_gpu_types([("H200", items)])
    assert types == ["h200-1x"]
    assert warnings == []

    # Also unwrap unknown dict wrapper key containing a list of SKU dicts.
    custom_wrapped = json.dumps({"offerings_v2": [{"type": "h100-1x", "gpu_count": 1, "vram_per_gpu_gb": 96}]})
    assert brev_halo.parse_brev_search_json(custom_wrapped)[0]["type"] == "h100-1x"


def test_parse_brev_search_json_and_select_warn_loudly_on_unexpected_keys(capsys):
    raw = json.dumps({"instances": [{"skuName": "h200-sxm", "numGpus": 1, "memoryGb": 141}]})
    items = brev_halo.parse_brev_search_json(raw)
    err = capsys.readouterr().err
    assert "WARNING:" in err
    assert "skuName" in err and "numGpus" in err and "memoryGb" in err

    types, warnings = brev_halo.select_single_gpu_types([("H200", items)])
    assert types == []
    assert any("WARNING:" in w and "skuName" in w and "numGpus" in w for w in warnings)


def test_ensure_instance_unwraps_search_dict_wrapper(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    ls_calls = iter(
        [
            json.dumps({"workspaces": []}),
            json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}),
        ]
    )
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, next(ls_calls))
        if cmd[:2] == ["brev", "search"]:
            return _ok(
                cmd,
                json.dumps(
                    {
                        "instances": [
                            {
                                "type": "h200-1x-wrapped",
                                "gpu_count": 1,
                                "vram_per_gpu_gb": 141,
                                "disk_max_gb": 500,
                                "price_per_hour": 3.5,
                            }
                        ]
                    }
                ),
            )
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = brev_halo.build_parser().parse_args(["smoke", "--gpu", "H200"])
    brev_halo.ensure_instance(args)

    create_cmds = [c for c in seen_cmds if c[:2] == ["brev", "create"]]
    assert len(create_cmds) == 1
    assert "h200-1x-wrapped" in create_cmds[0]


# Finding 5: poll brev ls --json until RUNNING after create, start, or transitional reused state


def test_ensure_instance_polls_after_create_until_running(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    ls_states = iter(
        [
            {"workspaces": []},
            {"workspaces": [{"name": "phoneref-halo", "status": "DEPLOYING"}]},
            {"workspaces": [{"name": "phoneref-halo", "status": "STARTING"}]},
            {"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]},
        ]
    )
    events: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["brev", "ls", "--json"]:
            state = next(ls_states)
            ws = state["workspaces"]
            events.append(f"ls:{ws[0]['status'] if ws else 'NONE'}")
            return _ok(cmd, json.dumps(state))
        if cmd[:2] == ["brev", "create"]:
            events.append("create")
            return _ok(cmd)
        if cmd[:2] == ["brev", "refresh"]:
            events.append("refresh")
            return _ok(cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = brev_halo.build_parser().parse_args(["smoke", "--instance-type", "h200-1x"])
    brev_halo.ensure_instance(args)
    assert events == ["ls:NONE", "create", "ls:DEPLOYING", "ls:STARTING", "ls:RUNNING", "refresh"]


@pytest.mark.parametrize(
    ("initial_status", "expect_start"),
    [("STOPPED", True), ("DEPLOYING", False)],
)
def test_ensure_instance_polls_after_start_and_transitional_reuse(monkeypatch, initial_status, expect_start):
    _patch_bins_and_sleep(monkeypatch)
    ls_states = iter(
        [
            {"workspaces": [{"name": "phoneref-halo", "status": initial_status}]},
            {"workspaces": [{"name": "phoneref-halo", "status": "STARTING"}]},
            {"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]},
        ]
    )
    events: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["brev", "ls", "--json"]:
            state = next(ls_states)
            events.append(f"ls:{state['workspaces'][0]['status']}")
            return _ok(cmd, json.dumps(state))
        if cmd[:2] == ["brev", "start"]:
            events.append("start")
            return _ok(cmd)
        if cmd[:2] == ["brev", "refresh"]:
            events.append("refresh")
            return _ok(cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = brev_halo.build_parser().parse_args(["smoke"])
    brev_halo.ensure_instance(args)

    expected = [f"ls:{initial_status}"]
    if expect_start:
        expected.append("start")
    expected.extend(["ls:STARTING", "ls:RUNNING", "refresh"])
    assert events == expected


def test_wait_for_instance_running_timeout_and_terminal_failure(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    ticks = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(brev_halo.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "STARTING"}]})),
    )
    with pytest.raises(TimeoutError, match="timed out"):
        brev_halo.wait_for_instance_running("phoneref-halo", timeout=5.0, poll_interval=1.0)

    monkeypatch.setattr(brev_halo.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "FAILED"}]})),
    )
    with pytest.raises(RuntimeError, match="terminal status 'FAILED'"):
        brev_halo.wait_for_instance_running("phoneref-halo", timeout=60.0, poll_interval=1.0)


# Finding 6: serve polls /v1/models until ready; prints docker logs and aborts before port-forward if exited


def test_serve_polls_v1_models_until_ready_then_port_forwards(monkeypatch):
    _patch_bins_and_sleep(monkeypatch)
    secret = "serve_token_secret_0123456789"
    monkeypatch.setenv("PHONEREF_SERVE_TOKEN", secret)
    events: list[str] = []
    probes = iter(
        [
            "STATE:running 0\nLOADING:URLError: Connection refused\n",
            'STATE:running 0\nREADY:200 {"object":"list","data":[{"id":"base"}]}\n',
        ]
    )

    def fake_run(cmd, **kwargs):
        assert secret not in " ".join(cmd), "PHONEREF_SERVE_TOKEN must never appear in argv"
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "/v1/models" in cmd[-1]:
            assert kwargs.get("input") and secret in kwargs["input"]
            out = next(probes)
            events.append("probe:" + ("ready" if "READY:" in out else "loading"))
            return _ok(cmd, out)
        if cmd[:2] == ["brev", "port-forward"]:
            events.append("port-forward")
            return _ok(cmd)
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    brev_halo.main(["serve"])
    assert events == ["probe:loading", "probe:ready", "port-forward"]


def test_serve_aborts_with_docker_logs_if_container_exited(monkeypatch, capsys):
    _patch_bins_and_sleep(monkeypatch)
    monkeypatch.setenv("PHONEREF_SERVE_TOKEN", "serve_token_secret_0123456789")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[:3] == ["brev", "ls", "--json"]:
            return _ok(cmd, json.dumps({"workspaces": [{"name": "phoneref-halo", "status": "RUNNING"}]}))
        if cmd[0] == "ssh" and "/v1/models" in cmd[-1]:
            return _ok(cmd, "STATE:exited 1\n")
        if cmd[0] == "ssh" and "logs --tail" in cmd[-1]:
            return _ok(cmd, "ValueError: adapter not found\n")
        return _ok(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exited before becoming ready"):
        brev_halo.main(["serve"])

    err = capsys.readouterr().err
    assert "ValueError: adapter not found" in err
    assert not any(c[:2] == ["brev", "port-forward"] for c in seen_cmds)


# Findings 7, 8, 9: _remote train logs before data prep, default --out-dir against repo root, HALO_IMAGE env


def test_remote_train_creates_log_and_meta_before_prepare_data(monkeypatch, tmp_path):
    runs_dir = tmp_path / "runs"
    halo_dir = tmp_path / "halo"
    halo_dir.mkdir()
    monkeypatch.setenv("PHONEREF_SRC", str(REPO))
    monkeypatch.setenv("PHONEREF_RUNS", str(runs_dir))
    monkeypatch.setenv("HALO_IMAGE", "custom.registry/halo:test-9.9")
    monkeypatch.setattr(brev_halo, "_halo_root", lambda: str(halo_dir))

    seen_log_arg: list[Path | None] = []

    def failing_prepare_data(halo_root, src_root, runs_root=Path("/runs"), log=None):
        seen_log_arg.append(log)
        assert log is not None and log.is_file()
        with log.open("a") as fh:
            fh.write("data prep failed here\n")
        raise RuntimeError("simulated data-prep failure")

    monkeypatch.setattr(brev_halo, "_prepare_data", failing_prepare_data)
    with pytest.raises(RuntimeError, match="simulated data-prep failure"):
        brev_halo.main(["_remote", "train", "--recipe", "phoneref-sft-500", "--run-name", "run-prep-fail"])

    assert len(seen_log_arg) == 1
    log_file = runs_dir / "logs" / "run-prep-fail.log"
    meta_file = runs_dir / "logs" / "run-prep-fail.meta.json"
    assert log_file.is_file()
    log_text = log_file.read_text()
    assert "# image custom.registry/halo:test-9.9" in log_text
    assert "data prep failed here" in log_text
    assert meta_file.is_file()
    meta = json.loads(meta_file.read_text())
    assert meta["data_hash"] == brev_halo.source_hash(REPO)
    assert meta["image"] == "custom.registry/halo:test-9.9"


def test_default_out_dir_resolves_against_repo_root_not_cwd(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(subprocess, "run", _fail_subprocess)
    monkeypatch.chdir(tmp_path)
    assert brev_halo.resolve_out_dir(None) == REPO / "runs" / "brev"
    brev_halo.main(["smoke", "--dry-run"])
    out = capsys.readouterr().out
    assert str(REPO / "runs" / "brev" / "smoke") in out
    assert str(tmp_path / "runs") not in out


def test_docker_run_passes_halo_image_env():
    paths = brev_halo.remote_paths("/home/ubuntu/workspace")
    shell = brev_halo.build_docker_run_shell(paths, "custom.ecr/halo:v2", ["prep", "--log-name", "p1"])
    assert "HALO_IMAGE=custom.ecr/halo:v2" in shell


def test_gitignore_ignores_runs_dir():
    lines = {line.strip() for line in (REPO / ".gitignore").read_text().splitlines()}
    assert "runs/" in lines
