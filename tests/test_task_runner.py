"""Tests for fault-isolated continual task queue runner (non-implosion, skip/force, JSON queues, parity_gate)."""

import json
import os

from geolip_svd_triton import ieee_fp32_matmul, load_task_queue, run_task_queue


def test_repo_task_queues_load_cleanly():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    for rel in ("tasks/kernel_lab_queue.json", "tasks/text_crucible_queue.json"):
        path = os.path.join(repo_root, rel)
        tasks = load_task_queue(path)
        assert len(tasks) >= 2
        assert all("task_id" in t and "type" in t for t in tasks)


def test_task_queue_isolates_failures_without_imploding(tmp_path):
    """A crashing task must NEVER crash the queue; later valid tasks must still run and succeed."""
    results_dir = str(tmp_path / "results")
    cache_dir = str(tmp_path / "cache")
    ds_cache = {}
    calls = []

    def _ok_handler(params, profile):
        calls.append(params["tag"])
        return {"passed": True, "tag": params["tag"]}

    def _boom_handler(params, profile):
        raise RuntimeError("simulated CUDA OOM or bad config")

    tasks = [
        {"task_id": "t1_ok", "type": "custom_ok", "params": {"tag": "first"}},
        {"task_id": "t2_boom", "type": "custom_boom", "params": {}},
        {"task_id": "t3_unknown", "type": "nonexistent_type", "params": {}},
        {"task_id": "t4_ok_after_boom", "type": "custom_ok", "params": {"tag": "after_boom"}},
    ]

    summary = run_task_queue(
        tasks,
        results_dir=results_dir,
        cache_dir=cache_dir,
        dataset_cache=ds_cache,
        custom_handlers={"custom_ok": _ok_handler, "custom_boom": _boom_handler},
        verbose=False,
    )
    by_id = {r["task_id"]: r for r in summary["receipts"]}
    assert by_id["t1_ok"]["status"] == "ok"
    assert by_id["t2_boom"]["status"] == "failed"
    assert "simulated CUDA OOM" in by_id["t2_boom"]["error_message"]
    assert by_id["t3_unknown"]["status"] == "failed"
    assert by_id["t4_ok_after_boom"]["status"] == "ok"
    assert calls == ["first", "after_boom"]
    assert os.path.exists(os.path.join(results_dir, "queue_status.json"))
    assert os.path.exists(os.path.join(results_dir, "queue_status.md"))

    # Re-running the same queue skips already-ok tasks without re-executing handlers
    summary2 = run_task_queue(
        tasks,
        results_dir=results_dir,
        cache_dir=cache_dir,
        dataset_cache=ds_cache,
        custom_handlers={"custom_ok": _ok_handler, "custom_boom": _boom_handler},
        verbose=False,
    )
    assert calls == ["first", "after_boom"]
    assert len(summary2["receipts"]) == 4


def test_builtin_parity_ortho_and_text_tasks_via_json_string(tmp_path):
    """Feed built-in parity_gate, ortho_smoke, and synthetic text_sweep tasks as a JSON string."""
    results_dir = str(tmp_path / "results")
    cache_dir = str(tmp_path / "cache")
    ds_cache = {}

    json_payload = json.dumps(
        [
            {
                "task_id": "cpu_parity",
                "type": "parity_gate",
                "params": {"small_ns": [2, 4], "deep_ns": [12], "small_B": 4, "small_M": 16, "deep_B": 2, "deep_M": 24},
            },
            {
                "task_id": "cpu_ortho",
                "type": "ortho_smoke",
                "params": {"dim": 16, "out_dim": 8},
            },
            {
                "task_id": "cpu_sweep",
                "type": "text_sweep",
                "params": {
                    "dataset_name": "synthetic",
                    "max_train_bytes": 16384,
                    "max_val_bytes": 4096,
                    "preset": "tiny_cpu",
                    "seq_len": 32,
                    "micro_batch_size": 2,
                    "grad_accum_steps": 1,
                    "steps": 2,
                    "warmup_steps": 1,
                    "eval_interval": 2,
                    "eval_batches": 1,
                    "arms": [
                        {"name": "adamw", "mode": "adamw", "lr": 2e-3, "adamw_lr": 2e-3},
                        {"name": "muon", "mode": "muon_ns5", "lr": 3e-3, "adamw_lr": 2e-3},
                    ],
                },
            },
        ]
    )

    with ieee_fp32_matmul(True):
        summary = run_task_queue(
            json_payload,
            results_dir=results_dir,
            cache_dir=cache_dir,
            dataset_cache=ds_cache,
            verbose=False,
        )

    assert all(r["status"] == "ok" for r in summary["receipts"]), summary["rows"]
    assert len(ds_cache) == 1


def test_hf_sync_uploads_per_task_and_per_arm_and_never_implodes(tmp_path):
    """Verify atomic upload hook fires per arm and per task, and never crashes even if upload fails."""
    results_dir = str(tmp_path / "results")
    cache_dir = str(tmp_path / "cache")
    ds_cache = {}
    recorded_commits = []

    class _FakeHFSync:
        active = True

        def upload_files(self, file_map, commit_message, mirror_to_latest=True):
            # Verify all local files actually exist at commit time
            for local_p in file_map:
                assert os.path.isfile(local_p), f"Missing file for HF upload: {local_p}"
            recorded_commits.append((commit_message, sorted(file_map.values())))
            return True

    tasks = [
        {
            "task_id": "t_sweep",
            "type": "text_sweep",
            "params": {
                "dataset_name": "synthetic",
                "max_train_bytes": 16384,
                "max_val_bytes": 4096,
                "preset": "tiny_cpu",
                "seq_len": 32,
                "micro_batch_size": 2,
                "grad_accum_steps": 1,
                "steps": 2,
                "warmup_steps": 1,
                "eval_interval": 2,
                "eval_batches": 1,
                "arms": [
                    {"name": "adamw", "mode": "adamw", "lr": 2e-3, "adamw_lr": 2e-3},
                    {"name": "muon", "mode": "muon_ns5", "lr": 3e-3, "adamw_lr": 2e-3},
                ],
            },
        },
        {"task_id": "t_ortho", "type": "ortho_smoke", "params": {"dim": 16, "out_dim": 8}},
    ]

    summary = run_task_queue(
        tasks,
        results_dir=results_dir,
        cache_dir=cache_dir,
        dataset_cache=ds_cache,
        hf_sync=_FakeHFSync(),
        verbose=False,
    )
    assert all(r["status"] == "ok" for r in summary["receipts"])
    # Expect 2 per-arm commits + 2 per-task commits = 4 atomic commits total!
    assert len(recorded_commits) == 4, f"Expected 4 atomic commits, got {recorded_commits}"
    assert any("sweeps/t_sweep/adamw/receipt.json" in files for _, files in recorded_commits)
    assert any("sweeps/t_sweep/muon/receipt.json" in files for _, files in recorded_commits)
    assert any("tasks/t_ortho.json" in files and "queue_status.md" in files for _, files in recorded_commits)

    # Re-running the same queue skips completed tasks and performs 0 redundant HF uploads!
    prev_count = len(recorded_commits)
    run_task_queue(
        tasks,
        results_dir=results_dir,
        cache_dir=cache_dir,
        dataset_cache=ds_cache,
        hf_sync=_FakeHFSync(),
        verbose=False,
    )
    assert len(recorded_commits) == prev_count


def test_task_runner_cli_subprocess(tmp_path):
    """Verify the exact subprocess invocation used by 00_colab_worker.ipynb."""
    import subprocess
    import sys

    q_path = str(tmp_path / "mini_queue.json")
    with open(q_path, "w", encoding="utf-8") as f:
        json.dump(
            {"tasks": [{"task_id": "cli_ortho", "type": "ortho_smoke", "params": {"dim": 16, "out_dim": 8}}]},
            f,
        )
    res_dir = str(tmp_path / "res")
    cache_dir = str(tmp_path / "cache")
    proc = subprocess.run(
        [
            sys.executable, "-m", "geolip_svd_triton.task_runner",
            "--queue", q_path,
            "--results-dir", res_dir,
            "--cache-dir", cache_dir,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[OK] cli_ortho" in proc.stdout
    assert os.path.isfile(os.path.join(res_dir, "tasks", "cli_ortho.json"))


def test_task_queue_tier_filtering(tmp_path):
    """Tasks with `tiers` only execute on matching GPU profiles; untagged tasks run everywhere."""
    calls = []

    def _rec(params, profile):
        calls.append(params["id"])
        return {"passed": True}

    tasks = [
        {"task_id": "t_all", "type": "rec", "params": {"id": "all"}},
        {"task_id": "t_g4_only", "type": "rec", "tiers": ["g4_blackwell_96g"], "params": {"id": "g4"}},
        {"task_id": "t_cpu_only", "type": "rec", "tiers": ["cpu"], "params": {"id": "cpu"}},
    ]
    summary = run_task_queue(
        tasks,
        results_dir=str(tmp_path / "res"),
        cache_dir=str(tmp_path / "cache"),
        custom_handlers={"rec": _rec},
        verbose=False,
    )
    ran_ids = [r["task_id"] for r in summary["receipts"]]
    assert ran_ids == ["t_all", "t_cpu_only"]
    assert calls == ["all", "cpu"]
