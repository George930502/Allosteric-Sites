"""Unit and integration tests for evalpipe.watchdog CPU-progress, wall-clock, and Docker liveness."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import evalpipe.watchdog as watchdog_mod
from evalpipe.contract import EvaluationRunReport, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.runner import evaluate_solver
from evalpipe.watchdog import (
    SolverComputeCeilingError,
    SolverStallError,
    get_active_watchdog_limits,
    run_monitored_subprocess,
    run_solver_with_watchdog,
)


def test_watchdog_stall_vs_active_progress_thread_safe_contextvars_and_runtime(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """CPU-progress watchdog separates stall vs active compute, logs true runtime_sec, and avoids os.environ races."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    seen_ctx: dict[str, Any] = {}

    class _StallSolver:
        metadata = SolverMetadata(
            solver_name="stall_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            seen_ctx["limits"] = get_active_watchdog_limits()
            seen_ctx["env_timeout"] = os.environ.get("EVALPIPE_SOLVER_TIMEOUT_SEC")
            seen_ctx["env_stall"] = os.environ.get("EVALPIPE_STALL_TIMEOUT_SEC")
            time.sleep(5.0)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[0.1] * len(st.residues),
                metadata=self.metadata,
            )

    rep_stall = evaluate_solver(
        _StallSolver(),
        tier="tier1_dev",
        mode="fast",
        timeout_sec=5.0,
        stall_timeout_sec=0.35,
        base_dir=ws,
    )
    assert rep_stall.records[0].status == "failed_stall"
    assert rep_stall.records[0].runtime_sec >= 0.25
    assert seen_ctx["limits"] == (5.0, 0.35, "cpu_progress")
    assert seen_ctx["env_timeout"] is None
    assert seen_ctx["env_stall"] is None
    assert "EVALPIPE_SOLVER_TIMEOUT_SEC" not in os.environ

    # Works identically off the main thread without SIGALRM
    bg_result: list[EvaluationRunReport] = []

    def _run_bg() -> None:
        bg_result.append(
            evaluate_solver(
                _StallSolver(),
                tier="tier1_dev",
                mode="fast",
                timeout_sec=5.0,
                stall_timeout_sec=0.35,
                base_dir=ws,
            )
        )

    th = threading.Thread(target=_run_bg)
    th.start()
    th.join(timeout=10.0)
    assert len(bg_result) == 1
    assert bg_result[0].records[0].status == "failed_stall"
    assert bg_result[0].records[0].runtime_sec >= 0.25

    # Active CPU-burning solver running 0.55s > stall_timeout_sec=0.25s survives
    class _ActiveCpuSolver:
        metadata = SolverMetadata(
            solver_name="active_cpu_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            end_t = time.perf_counter() + 0.55
            acc = 0.0
            while time.perf_counter() < end_t:
                acc += sum(i * i for i in range(500))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float((i + (acc % 1.0)) / len(st.residues)) for i in range(len(st.residues))],
                metadata=self.metadata,
            )

    rep_active = evaluate_solver(
        _ActiveCpuSolver(),
        tier="tier1_dev",
        mode="fast",
        timeout_sec=5.0,
        stall_timeout_sec=0.25,
        base_dir=ws,
    )
    assert rep_active.records[0].status == "ok"
    assert rep_active.records[0].runtime_sec >= 0.50

    # Active CPU solver exceeding compute ceiling triggers failed_compute_ceiling
    class _CeilingCpuSolver:
        metadata = SolverMetadata(
            solver_name="ceiling_cpu_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            end_t = time.perf_counter() + 5.0
            while time.perf_counter() < end_t:
                _ = sum(i * i for i in range(500))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=self.metadata,
            )

    rep_ceil = evaluate_solver(
        _CeilingCpuSolver(),
        tier="tier1_dev",
        mode="fast",
        timeout_sec=0.35,
        stall_timeout_sec=5.0,
        base_dir=ws,
    )
    assert rep_ceil.records[0].status == "failed_compute_ceiling"
    assert rep_ceil.records[0].runtime_sec >= 0.25

    # Crashing solver records failed_crash with non-zero runtime_sec
    class _CrashSolver:
        metadata = SolverMetadata(
            solver_name="crash_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            time.sleep(0.06)
            raise RuntimeError("boom")

    rep_crash = evaluate_solver(
        _CrashSolver(),
        tier="tier1_dev",
        mode="fast",
        timeout_sec=5.0,
        stall_timeout_sec=5.0,
        base_dir=ws,
    )
    assert rep_crash.records[0].status == "failed_crash"
    assert rep_crash.records[0].runtime_sec >= 0.05

    with pytest.raises(SolverStallError):
        run_monitored_subprocess(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_sec=5.0,
            stall_timeout_sec=0.30,
            poll_interval_sec=0.1,
        )


def test_watchdog_wall_clock_liveness_mode_allows_remote_wait_but_enforces_ceiling(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """liveness_mode='wall_clock' skips 0%-CPU stall kill while still enforcing timeout_sec ceiling."""
    struct, graph = make_synthetic_struct_and_graph(8)
    seen_mode: list[str] = []

    class _RemoteQpuSolver:
        metadata = SolverMetadata(
            solver_name="remote_qpu_wait",
            family="nisq_qaoa",
            paradigm="hardware_nisq",
            taxonomy_group="hardware_nisq",
            track="C",
            uses_orthosteric_seed=False,
            liveness_mode="wall_clock",
            hardware_provenance={"backend": "simulated_cloud_qpu"},
        )

        def __init__(self, sleep_sec: float) -> None:
            self._sleep = sleep_sec

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            _, _, mode = get_active_watchdog_limits()
            seen_mode.append(mode)
            time.sleep(self._sleep)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=self.metadata,
            )

    # 0%-CPU sleep for 0.45s > stall_timeout_sec=0.15s MUST survive under liveness_mode='wall_clock'
    out = run_solver_with_watchdog(
        _RemoteQpuSolver(sleep_sec=0.45),
        struct,
        graph,
        [],
        seed=42,
        timeout_sec=3.0,
        stall_timeout_sec=0.15,
    )
    assert len(out.residue_scores) == 8
    assert seen_mode == ["wall_clock"]

    # Compute ceiling timeout_sec=0.25s MUST still kill an over-ceiling remote wait
    with pytest.raises(SolverComputeCeilingError):
        run_solver_with_watchdog(
            _RemoteQpuSolver(sleep_sec=5.0),
            struct,
            graph,
            [],
            seed=42,
            timeout_sec=0.25,
            stall_timeout_sec=0.10,
        )

    # Subprocess with liveness_mode='wall_clock' also survives 0%-CPU wait past stall_timeout_sec
    proc = run_monitored_subprocess(
        [sys.executable, "-c", "import time; time.sleep(0.35); print('ok')"],
        timeout_sec=3.0,
        stall_timeout_sec=0.10,
        liveness_mode="wall_clock",
        poll_interval_sec=0.05,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "ok"


def test_watchdog_docker_liveness_orphan_reap_and_wait4_baseline_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Docker container CPU liveness, docker rm -f teardown, os.wait4 exact accounting, and baseline_pids isolation."""
    assert (
        watchdog_mod._extract_docker_container_name(
            "docker run --rm --name evalpipe-deeppocket-abc123 allostery/deeppocket:py310"
        )
        == "evalpipe-deeppocket-abc123"
    )
    assert (
        watchdog_mod._extract_docker_container_name(
            "/usr/local/bin/docker -H unix:///var/run/docker.sock run --name=evalpipe-mef-xyz img"
        )
        == "evalpipe-mef-xyz"
    )
    assert watchdog_mod._extract_docker_container_name("docker stats --no-stream foo") is None
    assert watchdog_mod._extract_docker_container_name("python3 worker.py --name notdocker") is None

    fake_ps = "\n".join(
        [
            "100 1 100 00:05.00 python3 parent.py",
            "200 100 200 01:30.00 docker run --name evalpipe-baseline-ignore img",
            "201 200 200 00:45.00 child_of_baseline",
            "300 100 300 00:12.50 docker run --rm --name evalpipe-live-solver img",
        ]
    )
    monkeypatch.setattr(
        watchdog_mod,
        "_run_cmd_exact_rusage",
        lambda cmd, timeout=2.0: (0, fake_ps, 0.004),
    )
    cpu_s, selected, cnames, ps_ovh = watchdog_mod._sample_process_tree_ps(
        100, include_root=False, exclude_pids={200}
    )
    assert cpu_s == pytest.approx(12.50)
    assert selected == [(300, 300)]
    assert cnames == ["evalpipe-live-solver"]
    assert ps_ovh == pytest.approx(0.004)
    monkeypatch.undo()

    busy_child = subprocess.Popen(
        [sys.executable, "-c", "sum(i * i for i in range(400000))"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    busy_child.wait(timeout=10.0)
    rc_true, _, exact_cpu = watchdog_mod._run_cmd_exact_rusage([sys.executable, "-c", "pass"], timeout=5.0)
    assert rc_true == 0
    assert 0.0 <= exact_cpu < 0.50

    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)

    def _run_docker_case(
        container_name: str,
        docker_cpu_pct: float,
        sleep_sec: float,
        timeout_sec: float,
        stall_timeout_sec: float,
    ) -> tuple[EvaluationRunReport, list[str]]:
        reaped: list[str] = []

        def _fake_sample_tree(
            root_pid: int,
            *,
            include_root: bool = False,
            exclude_pids: set[int] | None = None,
        ) -> tuple[float, list[tuple[int, int]], list[str], float]:
            if exclude_pids is None:
                return 0.0, [], [], 0.0
            return 0.0, [], [container_name], 0.0

        def _fake_docker_stats(names: list[str], *, timeout: float = 2.5) -> tuple[float, float]:
            assert container_name in names
            return docker_cpu_pct, 0.0

        def _fake_reap(names: list[str], *, timeout: float = 5.0) -> None:
            reaped.extend(names)

        monkeypatch.setattr(watchdog_mod, "_sample_process_tree_ps", _fake_sample_tree)
        monkeypatch.setattr(watchdog_mod, "_sample_docker_containers_cpu_pct", _fake_docker_stats)
        monkeypatch.setattr(watchdog_mod, "_reap_docker_containers", _fake_reap)

        class _DockerSleepSolver:
            metadata = SolverMetadata(
                solver_name=f"docker_{container_name}",
                family="test",
                paradigm="hybrid_prior",
                taxonomy_group="hybrid",
                hybrid_subtype="H-CD",
                track="B",
                uses_orthosteric_seed=False,
                uses_custom_graph=True,
                uses_external_ml=True,
            )

            def solve(
                self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42
            ) -> SolverOutput:
                time.sleep(sleep_sec)
                return SolverOutput(
                    target_id=st.pdb_id,
                    residue_keys=[r.key for r in st.residues],
                    residue_scores=[float(i) for i in range(len(st.residues))],
                    metadata=self.metadata,
                )

        try:
            rep = evaluate_solver(
                _DockerSleepSolver(),
                tier="tier1_dev",
                mode="fast",
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
                base_dir=ws,
            )
            return rep, reaped
        finally:
            monkeypatch.undo()

    rep_live, reaped_live = _run_docker_case(
        "evalpipe-deeppocket-live",
        docker_cpu_pct=184.5,
        sleep_sec=0.55,
        timeout_sec=5.0,
        stall_timeout_sec=0.25,
    )
    assert rep_live.records[0].status == "ok"
    assert rep_live.records[0].runtime_sec >= 0.50
    assert reaped_live == []

    rep_dead, reaped_dead = _run_docker_case(
        "evalpipe-deeppocket-deadlock",
        docker_cpu_pct=0.0,
        sleep_sec=5.0,
        timeout_sec=5.0,
        stall_timeout_sec=0.25,
    )
    assert rep_dead.records[0].status == "failed_stall"
    assert rep_dead.records[0].runtime_sec >= 0.20
    assert "evalpipe-deeppocket-deadlock" in reaped_dead

    rep_ceil, reaped_ceil = _run_docker_case(
        "evalpipe-mef-ceiling",
        docker_cpu_pct=200.0,
        sleep_sec=5.0,
        timeout_sec=0.30,
        stall_timeout_sec=5.0,
    )
    assert rep_ceil.records[0].status == "failed_compute_ceiling"
    assert rep_ceil.records[0].runtime_sec >= 0.20
    assert "evalpipe-mef-ceiling" in reaped_ceil
