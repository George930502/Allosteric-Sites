"""Unit and integration tests for evalpipe.watchdog CPU-progress, wall-clock, and Docker liveness."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import time
import warnings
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
            end_t = time.perf_counter() + 3.0
            while time.perf_counter() < end_t:
                time.sleep(0.02)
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
        stall_timeout_sec=0.22,
        base_dir=ws,
    )
    assert rep_stall.records[0].status == "failed_stall"
    assert rep_stall.records[0].runtime_sec >= 0.15
    assert seen_ctx["limits"] == (5.0, 0.22, "cpu_progress")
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
                stall_timeout_sec=0.22,
                base_dir=ws,
            )
        )

    th = threading.Thread(target=_run_bg)
    th.start()
    th.join(timeout=10.0)
    assert len(bg_result) == 1
    assert bg_result[0].records[0].status == "failed_stall"
    assert bg_result[0].records[0].runtime_sec >= 0.15

    # Active CPU-burning solver running 0.35s > stall_timeout_sec=0.18s survives
    class _ActiveCpuSolver:
        metadata = SolverMetadata(
            solver_name="active_cpu_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            end_t = time.perf_counter() + 0.35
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
        stall_timeout_sec=0.18,
        base_dir=ws,
    )
    assert rep_active.records[0].status == "ok"
    assert rep_active.records[0].runtime_sec >= 0.30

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
            end_t = time.perf_counter() + 3.0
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
        timeout_sec=0.22,
        stall_timeout_sec=5.0,
        base_dir=ws,
    )
    assert rep_ceil.records[0].status == "failed_compute_ceiling"
    assert rep_ceil.records[0].runtime_sec >= 0.15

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
            time.sleep(0.03)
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
    assert rep_crash.records[0].runtime_sec >= 0.02

    with pytest.raises(SolverStallError):
        run_monitored_subprocess(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_sec=5.0,
            stall_timeout_sec=0.20,
            poll_interval_sec=0.05,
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
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            liveness_mode="wall_clock",
            quantum_execution_mode="qpu_hardware",
            hardware_tier="analog_qpu",
            hardware_provenance={"backend_name": "simulated_cloud_qpu", "shots_per_circuit": 2000},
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

    # 0%-CPU sleep for 0.28s > stall_timeout_sec=0.10s MUST survive under liveness_mode='wall_clock'
    out = run_solver_with_watchdog(
        _RemoteQpuSolver(sleep_sec=0.28),
        struct,
        graph,
        [],
        seed=42,
        timeout_sec=3.0,
        stall_timeout_sec=0.10,
        poll_interval_sec=0.05,
    )
    assert len(out.residue_scores) == 8
    assert seen_mode == ["wall_clock"]

    # Compute ceiling timeout_sec=0.18s MUST still kill an over-ceiling remote wait
    with pytest.raises(SolverComputeCeilingError):
        run_solver_with_watchdog(
            _RemoteQpuSolver(sleep_sec=3.0),
            struct,
            graph,
            [],
            seed=42,
            timeout_sec=0.18,
            stall_timeout_sec=0.08,
            poll_interval_sec=0.05,
        )

    # Subprocess with liveness_mode='wall_clock' also survives 0%-CPU wait past stall_timeout_sec
    proc = run_monitored_subprocess(
        [sys.executable, "-c", "import time; time.sleep(0.22); print('ok')"],
        timeout_sec=3.0,
        stall_timeout_sec=0.08,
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
    cpu_s, selected, cnames, ps_ovh = watchdog_mod._sample_process_tree_ps(100, include_root=False, exclude_pids={200})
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
                training_source="synthetic_docker_test",
            )

            def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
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
        sleep_sec=0.30,
        timeout_sec=5.0,
        stall_timeout_sec=0.15,
    )
    assert rep_live.records[0].status == "ok"
    assert rep_live.records[0].runtime_sec >= 0.25
    assert reaped_live == []

    rep_dead, reaped_dead = _run_docker_case(
        "evalpipe-deeppocket-deadlock",
        docker_cpu_pct=0.0,
        sleep_sec=3.0,
        timeout_sec=5.0,
        stall_timeout_sec=0.18,
    )
    assert rep_dead.records[0].status == "failed_stall"
    assert rep_dead.records[0].runtime_sec >= 0.12
    assert "evalpipe-deeppocket-deadlock" in reaped_dead

    rep_ceil, reaped_ceil = _run_docker_case(
        "evalpipe-mef-ceiling",
        docker_cpu_pct=200.0,
        sleep_sec=3.0,
        timeout_sec=0.20,
        stall_timeout_sec=5.0,
    )
    assert rep_ceil.records[0].status == "failed_compute_ceiling"
    assert rep_ceil.records[0].runtime_sec >= 0.12
    assert "evalpipe-mef-ceiling" in reaped_ceil


def test_watchdog_gpu_simulator_mode_and_nvidia_smi_liveness(
    monkeypatch: pytest.MonkeyPatch,
    make_synthetic_struct_and_graph: Any,
) -> None:
    """gpu_simulator mode and GPU util polling prevent false stalls on CUDA sync while catching idle deadlocks."""
    struct, graph = make_synthetic_struct_and_graph(8)

    class _GpuSimSolver:
        metadata = SolverMetadata(
            solver_name="gpu_statevector_sim",
            family="quantum_sim",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            liveness_mode="gpu_simulator",
            quantum_execution_mode="statevector",
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "n_qubits": 12,
                "n_1q_gates": 60,
                "n_2q_gates": 48,
                "depth_2q": 16,
                "gate_basis": "cx_rz",
            },
        )

        def __init__(self, sleep_sec: float) -> None:
            self._sleep = sleep_sec

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            time.sleep(self._sleep)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=self.metadata,
            )

    # 1. Active GPU (85% util) keeps host-sleeping solver alive past stall_timeout_sec
    monkeypatch.setattr(
        watchdog_mod,
        "_sample_gpu_utilization_pct",
        lambda *, monitored_pids=None, timeout=2.0: (85.0, 0.0),
    )
    out_gpu_busy = run_solver_with_watchdog(
        _GpuSimSolver(0.26),
        struct,
        graph,
        [],
        seed=42,
        timeout_sec=3.0,
        stall_timeout_sec=0.10,
        poll_interval_sec=0.05,
    )
    assert len(out_gpu_busy.residue_scores) == 8

    # 2. Genuine GPU + CPU deadlock (0% GPU util, 0% host CPU) is still killed by SolverStallError
    monkeypatch.setattr(
        watchdog_mod,
        "_sample_gpu_utilization_pct",
        lambda *, monitored_pids=None, timeout=2.0: (0.0, 0.0),
    )
    with pytest.raises(SolverStallError):
        run_solver_with_watchdog(
            _GpuSimSolver(3.0),
            struct,
            graph,
            [],
            seed=42,
            timeout_sec=3.0,
            stall_timeout_sec=0.16,
            poll_interval_sec=0.05,
        )

    # 3. Host without nvidia-smi (-1.0 sentinel): gpu_simulator skips false stall kills while enforcing timeout_sec
    monkeypatch.setattr(
        watchdog_mod,
        "_sample_gpu_utilization_pct",
        lambda *, monitored_pids=None, timeout=2.0: (-1.0, 0.0),
    )
    out_no_smi = run_solver_with_watchdog(
        _GpuSimSolver(0.24),
        struct,
        graph,
        [],
        seed=42,
        timeout_sec=3.0,
        stall_timeout_sec=0.10,
        poll_interval_sec=0.05,
    )
    assert len(out_no_smi.residue_scores) == 8
    with pytest.raises(SolverComputeCeilingError):
        run_solver_with_watchdog(
            _GpuSimSolver(3.0),
            struct,
            graph,
            [],
            seed=42,
            timeout_sec=0.18,
            stall_timeout_sec=0.08,
            poll_interval_sec=0.05,
        )

    # 4. Multi-tenant GPU isolation: cpu_progress NEVER polls GPU util, and foreign-PID GPU load returns 0.0%
    gpu_probe_calls: list[set[int] | None] = []

    def _busy_gpu_probe(*, monitored_pids: set[int] | None = None, timeout: float = 2.0) -> tuple[float, float]:
        gpu_probe_calls.append(monitored_pids)
        return 98.0, 0.0

    monkeypatch.setattr(watchdog_mod, "_sample_gpu_utilization_pct", _busy_gpu_probe)
    with pytest.raises(SolverStallError):
        run_solver_with_watchdog(
            _GpuSimSolver(3.0),
            struct,
            graph,
            [],
            seed=42,
            timeout_sec=3.0,
            stall_timeout_sec=0.16,
            liveness_mode="cpu_progress",
            poll_interval_sec=0.05,
        )
    assert gpu_probe_calls == []

    # Direct PID + GPU-UUID scoping check in _sample_gpu_utilization_pct
    monkeypatch.undo()
    monkeypatch.setattr(
        watchdog_mod.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None
    )

    def _fake_nvidia_smi(cmd: list[str], *, timeout: float = 2.0) -> tuple[int, str, float]:
        if "--query-compute-apps=pid,gpu_uuid" in cmd:
            return 0, "10001, GPU-0000\n99999, GPU-1111\n", 0.001
        if "--query-gpu=uuid,utilization.gpu" in cmd:
            return 0, "GPU-0000, 0\nGPU-1111, 98\n", 0.001
        return 0, "98\n", 0.001

    monkeypatch.setattr(watchdog_mod, "_run_cmd_exact_rusage", _fake_nvidia_smi)
    # Idle monitored PID on GPU-0 MUST see 0.0%, NOT foreign tenant's 98% on GPU-1!
    pct_idle_gpu0, _ = watchdog_mod._sample_gpu_utilization_pct(monitored_pids={10001})
    assert pct_idle_gpu0 == 0.0
    # Monitored PID on busy GPU-1 sees 98.0%
    pct_owned_gpu1, _ = watchdog_mod._sample_gpu_utilization_pct(monitored_pids={99999})
    assert pct_owned_gpu1 == 98.0
    # Unlisted PID sees 0.0%
    pct_unlisted, _ = watchdog_mod._sample_gpu_utilization_pct(monitored_pids={55555})
    assert pct_unlisted == 0.0

    # rc_apps != 0 MUST fail closed to 0.0% (never fall through to unscoped GPU util)
    def _fake_apps_fail(cmd: list[str], *, timeout: float = 2.0) -> tuple[int, str, float]:
        if "--query-compute-apps=pid,gpu_uuid" in cmd:
            return 1, "", 0.001
        return 0, "95\n", 0.001

    monkeypatch.setattr(watchdog_mod, "_run_cmd_exact_rusage", _fake_apps_fail)
    pct_rc_fail, _ = watchdog_mod._sample_gpu_utilization_pct(monitored_pids={10001})
    assert pct_rc_fail == 0.0

    # run_monitored_subprocess MUST override pre-existing outer EVALPIPE_SOLVER_TIMEOUT_SEC
    monkeypatch.setenv("EVALPIPE_SOLVER_TIMEOUT_SEC", "99999")
    monkeypatch.setenv("EVALPIPE_STALL_TIMEOUT_SEC", "88888")
    proc_env = run_monitored_subprocess(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['EVALPIPE_SOLVER_TIMEOUT_SEC'], os.environ['EVALPIPE_STALL_TIMEOUT_SEC'])",
        ],
        timeout_sec=12.0,
        stall_timeout_sec=5.0,
        liveness_mode="wall_clock",
    )
    assert proc_env.stdout.strip() == "12.0 5.0"

    # Docstring consistency: cpu_progress explicitly documents never polling nvidia-smi
    assert "CPU/Docker/GPU" not in (run_solver_with_watchdog.__doc__ or "")


def test_extract_docker_container_name_stops_at_positional_image() -> None:
    """_extract_docker_container_name ignores --name inside container command args after IMAGE."""
    assert (
        watchdog_mod._extract_docker_container_name(
            "docker run --rm --name my_solver_1 img:latest python run.py --name inner"
        )
        == "my_solver_1"
    )
    assert (
        watchdog_mod._extract_docker_container_name(
            "docker run --rm -v /a:/b -e FOO=1 --gpus all --name my_solver_2 img:latest --name inner"
        )
        == "my_solver_2"
    )
    assert (
        watchdog_mod._extract_docker_container_name("docker run -itw /work --name=my_solver_3 img:latest arg")
        == "my_solver_3"
    )
    assert (
        watchdog_mod._extract_docker_container_name("docker run --rm img:latest python run.py --name not_a_container")
        is None
    )
    assert (
        watchdog_mod._extract_docker_container_name(
            "docker run --rm -v /tmp:/work -w /work img:latest --name=not_a_container"
        )
        is None
    )
    assert watchdog_mod._extract_docker_container_name("docker run --rm -- img:latest --name not_a_container") is None


def test_watchdog_podman_runtime_propagation_and_docker_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parse docker/podman container run + global TLS flags and propagate runtime_exe to stats/reap."""
    # 1. _extract_container_runtime_and_name handles optional 'container' subcommand, TLS/context global flags, and argv sequences
    assert watchdog_mod._extract_container_runtime_and_name(
        "docker container run --rm --name c_sub ubuntu python app.py --name inner"
    ) == ("docker", "c_sub")
    assert watchdog_mod._extract_container_runtime_and_name(
        "docker --tlscacert /ca.pem --tlscert /cert.pem --tlskey /key.pem run --name c_tls ubuntu"
    ) == ("docker", "c_tls")
    assert watchdog_mod._extract_container_runtime_and_name(
        ["/usr/bin/podman", "--url", "unix:///run/podman.sock", "container", "run", "--name=p_cont", "alpine"]
    ) == ("podman", "p_cont")
    assert watchdog_mod._extract_docker_container_name("docker container run --name c_sub ubuntu") == "c_sub"
    assert watchdog_mod._extract_docker_container_name("docker --tlscacert /ca.pem run --name c_tls ubuntu") == "c_tls"
    assert watchdog_mod._extract_container_runtime_and_name("docker container ls --name foo") is None
    assert watchdog_mod._extract_container_runtime_and_name("podman container run --rm ubuntu --name inner") is None

    # 2. _sample_process_tree_ps preserves podman runtime -> _sample_docker_containers_cpu_pct & _reap_docker_containers invoke podman!
    fake_ps = "\n".join(
        [
            "100 1 100 00:01.00 python3 parent.py",
            "200 100 200 00:05.00 /usr/bin/podman container run --rm --name pod_worker_1 img:latest",
            "201 100 201 00:03.00 docker --tlscacert /ca.pem run --name doc_worker_1 img:latest",
        ]
    )
    recorded_cmds: list[list[str]] = []

    def _fake_exec(cmd: list[str], *, timeout: float = 2.0) -> tuple[int, str, float]:
        _ = timeout
        recorded_cmds.append(list(cmd))
        if cmd[0] == "ps":
            return 0, fake_ps, 0.002
        if cmd[0] == "podman" and cmd[1] == "stats":
            return 0, "87.5%\n", 0.003
        if cmd[0] == "docker" and cmd[1] == "stats":
            return 0, "12.0%\n", 0.002
        return 0, "", 0.001

    monkeypatch.setattr(watchdog_mod, "_run_cmd_exact_rusage", _fake_exec)
    _, _, cnames, _ = watchdog_mod._sample_process_tree_ps(100, include_root=False)
    assert cnames == ["pod_worker_1", "doc_worker_1"]

    max_pct, helper_cpu = watchdog_mod._sample_docker_containers_cpu_pct(cnames)
    assert max_pct == pytest.approx(87.5)
    assert helper_cpu == pytest.approx(0.005)
    assert any(c[:2] == ["podman", "stats"] and "pod_worker_1" in c for c in recorded_cmds)
    assert any(c[:2] == ["docker", "stats"] and "doc_worker_1" in c for c in recorded_cmds)

    watchdog_mod._reap_docker_containers(cnames)
    assert ["podman", "rm", "-f", "pod_worker_1"] in recorded_cmds
    assert ["docker", "rm", "-f", "doc_worker_1"] in recorded_cmds


def test_watchdog_case_insensitive_podman_and_combined_global_flags() -> None:
    """Case-insensitive string prefilter, -c, combined global flags (-DH/-rc), and Podman flags."""
    cases = [
        ("/usr/bin/Docker run --name c3 alpine", ("docker", "c3")),
        ("PODMAN run --name p0 alpine", ("podman", "p0")),
        ("docker -c myctx run --name c1 alpine", ("docker", "c1")),
        ("podman -c myconn run --name p1 alpine", ("podman", "p1")),
        ("docker -DH tcp://127.0.0.1:2375 run --name c2 alpine", ("docker", "c2")),
        ("podman -rc myconn run --name p5 alpine", ("podman", "p5")),
        ("podman --cgroup-manager systemd run --name p2 alpine", ("podman", "p2")),
        ("podman --runtime /usr/bin/crun run --name p3 alpine", ("podman", "p3")),
        (
            "podman --events-backend file --hooks-dir /etc/h --conmon /bin/cm --module m run --name p6 alpine",
            ("podman", "p6"),
        ),
        ("podman run --pod mypod --secret mysec --name p4 alpine", ("podman", "p4")),
    ]
    for cmd, expected in cases:
        assert watchdog_mod._extract_container_runtime_and_name(cmd) == expected, cmd


def test_watchdog_podman_run_value_flags() -> None:
    """Podman run value-taking flags before --name do not prematurely terminate scanning."""
    cases = [
        ("podman run --arch amd64 --name box_arch alpine", ("podman", "box_arch")),
        ("podman run --os linux --name box_os alpine", ("podman", "box_os")),
        ("podman run --timeout 60 --name box_timeout alpine", ("podman", "box_timeout")),
        ("podman run --systemd always --name box_sysd alpine", ("podman", "box_sysd")),
        ("podman run --seccomp-policy default --name box_sec alpine", ("podman", "box_sec")),
        ("podman run --hosts-file /etc/hosts --retry 3 --retry-delay 2s --name box_net alpine", ("podman", "box_net")),
        ("podman run --chrootdirs /tmp --passwd-entry p --group-entry g --name box_fs alpine", ("podman", "box_fs")),
        (
            "podman run --pidfile /tmp/p.pid --personality linux --requires other --name box_proc alpine",
            ("podman", "box_proc"),
        ),
        (
            "podman run --rootfs /srv/root --sdnotify container --sdnotify-conmon conmon --name box_sd alpine",
            ("podman", "box_sd"),
        ),
        (
            "podman run --image-volume bind --init-path /usr/bin/catatonit --shm-size-systemd 64m --unsetenv FOO --name box_misc alpine",
            ("podman", "box_misc"),
        ),
    ]
    for cmd, expected in cases:
        assert watchdog_mod._extract_container_runtime_and_name(cmd) == expected, cmd


def test_watchdog_podman5_run_and_global_value_flags() -> None:
    """Additional Podman 5.x run and global value flags before --name are parsed accurately."""
    cases = [
        ("podman run --health-on-failure kill --name ctr_hof alpine", ("podman", "ctr_hof")),
        ("podman run --env-merge FOO=bar --name ctr_em alpine", ("podman", "ctr_em")),
        ("podman run --preserve-fds 2 --name ctr_pfds alpine", ("podman", "ctr_pfds")),
        ("podman run --health-startup-cmd /bin/true --decryption-key k.pem --name ctr_hs alpine", ("podman", "ctr_hs")),
        ("podman --cdi-spec-dir /etc/cdi run --name ctr_cdi alpine", ("podman", "ctr_cdi")),
        (
            "podman --imagestore /var/img --runtime-flag debug --volumepath /var/vol run --name ctr_glob alpine",
            ("podman", "ctr_glob"),
        ),
    ]
    for cmd, expected in cases:
        assert watchdog_mod._extract_container_runtime_and_name(cmd) == expected, cmd


def test_watchdog_podman5_tls_details_and_short_q_flags() -> None:
    """Podman 5.x --tls-details / --tls-details-file global flags and combined short -q run flags parse cleanly."""
    cases = [
        (["podman", "--tls-details", "/etc/tls.yaml", "run", "--name", "ctr1", "alpine"], ("podman", "ctr1")),
        ("podman --tls-details-file /etc/tls.json run --name ctr18 alpine sleep 5", ("podman", "ctr18")),
        (["podman", "run", "-qe", "FOO=1", "--name", "ctr2", "alpine"], ("podman", "ctr2")),
        ("podman run -qitd --name ctr35 alpine sleep 5", ("podman", "ctr35")),
    ]
    for cmd, expected in cases:
        assert watchdog_mod._extract_container_runtime_and_name(cmd) == expected, cmd


def test_watchdog_repeated_name_flag_last_wins() -> None:
    """Repeated --name flags follow Docker/Podman pflag last-value-wins semantics before IMAGE/--."""
    cases = [
        ("docker run --name first_c --name second_c img", ("docker", "second_c")),
        ("docker run --name=first_c --name second_c img --name fake", ("docker", "second_c")),
        ("podman run --name c1 --name=c2 --rm img --name ignored", ("podman", "c2")),
        ("docker run --name c1 -- --name ignored", ("docker", "c1")),
        ("docker run --name c1 --name", None),
        ("docker run --name c1 --name -bad img", None),
    ]
    for cmd, expected in cases:
        assert watchdog_mod._extract_container_runtime_and_name(cmd) == expected, cmd


def test_watchdog_validates_poll_interval_and_timeouts(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """run_monitored_subprocess and run_solver_with_watchdog reject invalid poll_interval_sec and timeouts upfront."""
    for bad_kw in (
        {"poll_interval_sec": 0.0, "timeout_sec": 2.0},
        {"poll_interval_sec": -1.0, "timeout_sec": 2.0},
        {"poll_interval_sec": float("nan"), "timeout_sec": 2.0},
        {"poll_interval_sec": float("inf"), "timeout_sec": 2.0},
        {"poll_interval_sec": True, "timeout_sec": 2.0},
        {"poll_interval_sec": 1.0 + 0j, "timeout_sec": 2.0},
        {"timeout_sec": float("nan")},
        {"timeout_sec": float("inf")},
        {"timeout_sec": -1.0},
        {"timeout_sec": True},
        {"stall_timeout_sec": float("nan")},
        {"stall_timeout_sec": -0.5},
        {"stall_timeout_sec": False},
    ):
        with pytest.raises(ValueError):
            run_monitored_subprocess([sys.executable, "-c", "pass"], **bad_kw)  # type: ignore[arg-type]

    # Explicit 0.0 timeout_sec / stall_timeout_sec cleanly disables monitoring without error
    proc_ok = run_monitored_subprocess(
        [sys.executable, "-c", "print('ok')"],
        timeout_sec=0.0,
        stall_timeout_sec=0.0,
        poll_interval_sec=0.1,
    )
    assert proc_ok.returncode == 0

    struct, graph = make_synthetic_struct_and_graph(6)

    class _FastSolver:
        metadata = SolverMetadata(
            solver_name="fast_watchdog_solver",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=self.metadata,
            )

    for bad_kw in (
        {"poll_interval_sec": 0.0},
        {"poll_interval_sec": float("nan")},
        {"timeout_sec": float("nan")},
        {"stall_timeout_sec": -1.0},
        {"timeout_sec": True},
    ):
        with pytest.raises(ValueError):
            run_solver_with_watchdog(_FastSolver(), struct, graph, [], seed=42, **bad_kw)  # type: ignore[arg-type]


def test_run_monitored_subprocess_closes_pipes_without_resource_warning() -> None:
    """Subprocess kills (stall & compute ceiling) and normal runs emit zero ResourceWarning pipe leaks."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        # 1. Stall kill closes stdout/stderr pipes cleanly
        with pytest.raises(SolverStallError):
            run_monitored_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout_sec=5.0,
                stall_timeout_sec=0.18,
                poll_interval_sec=0.05,
                capture_output=True,
                text=True,
            )

        # 2. Compute ceiling kill with stdin/stdout/stderr pipes closes all FDs cleanly
        with pytest.raises(SolverComputeCeilingError):
            run_monitored_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout_sec=0.18,
                stall_timeout_sec=5.0,
                liveness_mode="wall_clock",
                poll_interval_sec=0.05,
                input="hello\n",
                capture_output=True,
                text=True,
            )

        # 3. Normal exit with stdin/stdout/stderr pipes closes cleanly
        ok_proc = run_monitored_subprocess(
            [sys.executable, "-c", "import sys; print(sys.stdin.read().strip())"],
            timeout_sec=5.0,
            stall_timeout_sec=5.0,
            input="ok-pipe",
            capture_output=True,
            text=True,
        )
        assert ok_proc.returncode == 0
        assert ok_proc.stdout.strip() == "ok-pipe"

        gc.collect()

    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert resource_warnings == [], f"Leaked pipe ResourceWarnings: {[str(w.message) for w in resource_warnings]}"
