"""CPU-progress, GPU-simulator, wall-clock, and Docker container liveness watchdog for solver execution.

Provides:
- ``run_monitored_subprocess``: runs an external command in its own POSIX session with
  exact per-child ``os.wait4`` CPU accounting, optional GPU utilization polling
  (``nvidia-smi``), Docker container CPU polling/teardown, and ``liveness_mode``
  (``"cpu_progress"``, ``"gpu_simulator"``, or ``"wall_clock"``).
- ``run_solver_with_watchdog``: invokes ``solver.solve(...)`` under thread-safe
  ``contextvars`` timeout plumbing (no global ``os.environ`` mutation race), cleanly
  supporting local CPU solvers (``"cpu_progress"``), GPU / statevector / tensor-network
  simulators (``"gpu_simulator"``), and remote QPU / cloud hardware queues (``"wall_clock"``).
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import math
import os
import resource
import selectors
import shlex
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evalpipe._validation import validate_finite_float
from evalpipe.contract import AllostericSolver, LivenessMode, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

DEFAULT_TIMEOUT_SEC: float = 7200.0
DEFAULT_STALL_TIMEOUT_SEC: float = 300.0
DEFAULT_WATCHDOG_POLL_SEC: float = 5.0
_VALID_LIVENESS_MODES: tuple[LivenessMode, ...] = ("cpu_progress", "gpu_simulator", "wall_clock")

_ACTIVE_TIMEOUT_SEC: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "evalpipe_active_timeout_sec", default=None
)
_ACTIVE_STALL_TIMEOUT_SEC: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "evalpipe_active_stall_timeout_sec", default=None
)
_ACTIVE_LIVENESS_MODE: contextvars.ContextVar[LivenessMode | None] = contextvars.ContextVar(
    "evalpipe_active_liveness_mode", default=None
)
_SIGALRM_LOCK = threading.Lock()


class SolverStallError(TimeoutError):
    """Raised by the CPU-progress liveness watchdog on zero CPU progress for ``stall_timeout_sec``."""


class SolverComputeCeilingError(TimeoutError):
    """Raised by the watchdog when active solver execution exceeds ``timeout_sec``."""


def _parse_ps_time_to_sec(raw: str) -> float:
    """Parse POSIX ``ps`` cumulative CPU time (``[[dd-]hh:]mm:ss[.ff]``) into seconds."""
    s = raw.strip()
    if not s:
        return 0.0
    days = 0.0
    if "-" in s:
        d_part, s = s.split("-", 1)
        try:
            days = float(d_part)
        except ValueError:
            days = 0.0
    parts = s.split(":")
    try:
        if len(parts) == 3:
            hrs = float(parts[0])
            mins = float(parts[1])
            secs = float(parts[2])
            return days * 86400.0 + hrs * 3600.0 + mins * 60.0 + secs
        if len(parts) == 2:
            mins = float(parts[0])
            secs = float(parts[1])
            return days * 86400.0 + mins * 60.0 + secs
        return days * 86400.0 + float(parts[0])
    except ValueError:
        return 0.0


def _run_cmd_exact_rusage(
    cmd: Sequence[str],
    *,
    timeout: float = 2.0,
) -> tuple[int, str, float]:
    """Run ``cmd`` and reap it with ``os.wait4`` to measure ONLY that child's exact CPU time.

    Avoids the process-wide ``RUSAGE_CHILDREN`` race where a concurrent solver child
    exiting during a watchdog helper call would have its CPU time misattributed to
    watchdog overhead.
    """
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return -1, "", 0.0

    chunks: list[bytes] = []
    timed_out = False
    stdout_pipe = proc.stdout
    deadline = time.monotonic() + max(0.05, float(timeout))
    try:
        if stdout_pipe is not None:
            os.set_blocking(stdout_pipe.fileno(), False)
            with selectors.DefaultSelector() as sel:
                sel.register(stdout_pipe, selectors.EVENT_READ)
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        timed_out = True
                        break
                    events = sel.select(timeout=min(rem, 0.2))
                    if not events:
                        if proc.poll() is not None:
                            while True:
                                try:
                                    data = os.read(stdout_pipe.fileno(), 65536)
                                except BlockingIOError:
                                    break
                                if not data:
                                    break
                                chunks.append(data)
                            break
                        continue
                    eof = False
                    while True:
                        try:
                            data = os.read(stdout_pipe.fileno(), 65536)
                        except BlockingIOError:
                            break
                        if not data:
                            eof = True
                            break
                        chunks.append(data)
                    if eof:
                        break
    except Exception:
        timed_out = True
    finally:
        if stdout_pipe is not None:
            with contextlib.suppress(OSError):
                stdout_pipe.close()

    if timed_out:
        with contextlib.suppress(OSError):
            proc.kill()

    child_cpu = 0.0
    rc = -1
    if hasattr(os, "wait4"):
        try:
            _, status, ru = os.wait4(proc.pid, 0)
            rc = os.waitstatus_to_exitcode(status)
            proc.returncode = rc
            child_cpu = max(0.0, float(ru.ru_utime + ru.ru_stime))
        except ChildProcessError:
            rc = int(proc.returncode) if proc.returncode is not None else -1
        except Exception:
            with contextlib.suppress(Exception):
                rc = int(proc.wait(timeout=1.0))
    else:
        with contextlib.suppress(Exception):
            rc = int(proc.wait(timeout=1.0))

    if timed_out:
        return -1, "", child_cpu
    text_out = b"".join(chunks).decode("utf-8", errors="replace")
    return rc, text_out, child_cpu


_DOCKER_RUN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-a",
        "--attach",
        "--add-host",
        "--annotation",
        "--arch",
        "--authfile",
        "--blkio-weight",
        "--blkio-weight-device",
        "--cap-add",
        "--cap-drop",
        "--cgroup-conf",
        "--cgroup-parent",
        "--cgroupns",
        "--cgroups",
        "--chrootdirs",
        "--cidfile",
        "--conmon-pidfile",
        "--cpu-period",
        "--cpu-quota",
        "--cpu-rt-period",
        "--cpu-rt-runtime",
        "-c",
        "--cpu-shares",
        "--cpus",
        "--cpuset-cpus",
        "--cpuset-mems",
        "--decryption-key",
        "--detach-keys",
        "--device",
        "--device-cgroup-rule",
        "--device-read-bps",
        "--device-read-iops",
        "--device-write-bps",
        "--device-write-iops",
        "--dns",
        "--dns-opt",
        "--dns-option",
        "--dns-search",
        "--domainname",
        "--entrypoint",
        "-e",
        "--env",
        "--env-file",
        "--env-merge",
        "--expose",
        "--gidmap",
        "--gpus",
        "--group-add",
        "--group-entry",
        "--health-cmd",
        "--health-interval",
        "--health-log-destination",
        "--health-max-log-count",
        "--health-max-log-size",
        "--health-on-failure",
        "--health-retries",
        "--health-start-interval",
        "--health-start-period",
        "--health-startup-cmd",
        "--health-startup-interval",
        "--health-startup-retries",
        "--health-startup-success",
        "--health-startup-timeout",
        "--health-timeout",
        "-h",
        "--hostname",
        "--hosts-file",
        "--hostuser",
        "--image-volume",
        "--init-ctr",
        "--init-path",
        "--ip",
        "--ip6",
        "--ipc",
        "--isolation",
        "--kernel-memory",
        "-l",
        "--label",
        "--label-file",
        "--link",
        "--link-local-ip",
        "--log-driver",
        "--log-opt",
        "--mac-address",
        "-m",
        "--memory",
        "--memory-reservation",
        "--memory-swap",
        "--memory-swappiness",
        "--mount",
        "--net",
        "--net-alias",
        "--network",
        "--network-alias",
        "--oom-score-adj",
        "--os",
        "--passwd-entry",
        "--personality",
        "--pid",
        "--pidfile",
        "--pids-limit",
        "--platform",
        "--pod",
        "--pod-id-file",
        "--preserve-fd",
        "--preserve-fds",
        "-p",
        "--publish",
        "--pull",
        "--rdt-class",
        "--requires",
        "--restart",
        "--retry",
        "--retry-delay",
        "--rootfs",
        "--runtime",
        "--sdnotify",
        "--sdnotify-conmon",
        "--seccomp-policy",
        "--secret",
        "--security-opt",
        "--shm-size",
        "--shm-size-systemd",
        "--stop-signal",
        "--stop-timeout",
        "--storage-opt",
        "--subgidname",
        "--subuidname",
        "--sysctl",
        "--systemd",
        "--timeout",
        "--tmpfs",
        "--tz",
        "--uidmap",
        "--ulimit",
        "--umask",
        "--unsetenv",
        "-u",
        "--user",
        "--userns",
        "--uts",
        "--variant",
        "-v",
        "--volume",
        "--volume-driver",
        "--volumes-from",
        "-w",
        "--workdir",
    }
)


_DOCKER_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-H",
        "--host",
        "-c",
        "--context",
        "--config",
        "-l",
        "--log-level",
        "--tlscacert",
        "--tlscert",
        "--tlskey",
        "--tls-details",
        "--tls-details-file",
        "--cdi-spec-dir",
        "--cgroup-manager",
        "--cni-config-dir",
        "--conmon",
        "--connection",
        "--default-mounts-file",
        "--events-backend",
        "--hooks-dir",
        "--identity",
        "--imagestore",
        "--module",
        "--namespace",
        "--network-cmd-path",
        "--network-config-dir",
        "--root",
        "--runroot",
        "--runtime",
        "--runtime-flag",
        "--ssh",
        "--storage-driver",
        "--storage-opt",
        "--tmpdir",
        "--url",
        "--volumepath",
    }
)


_DOCKER_GLOBAL_BOOL_SHORT_FLAGS: frozenset[str] = frozenset({"D", "r"})


class _ContainerSpec(str):
    """Container name string carrying its detected runtime executable (``docker`` or ``podman``)."""

    runtime_exe: str

    def __new__(cls, name: str, runtime_exe: str = "docker") -> _ContainerSpec:
        rt = runtime_exe.lower() if runtime_exe.lower() in ("docker", "podman") else "docker"
        obj = super().__new__(cls, name)
        obj.runtime_exe = rt
        return obj


def _normalize_container_entries(
    container_names: Sequence[str | tuple[str, str]],
    *,
    default_runtime: str = "docker",
) -> list[tuple[str, str]]:
    """Normalize container specs (``str``, ``_ContainerSpec``, or ``(runtime, name)``) into unique ``(runtime, name)`` pairs."""
    fallback_rt = default_runtime.lower() if default_runtime.lower() in ("docker", "podman") else "docker"
    seen: dict[tuple[str, str], None] = {}
    for item in container_names:
        if isinstance(item, tuple) and len(item) == 2:
            rt_raw, cname_raw = item
            rt = str(rt_raw).strip().lower()
            rt = rt if rt in ("docker", "podman") else fallback_rt
            cname = str(cname_raw).strip()
        elif isinstance(item, str):
            rt = getattr(item, "runtime_exe", fallback_rt)
            rt = rt if rt in ("docker", "podman") else fallback_rt
            cname = str(item).strip()
        else:
            continue
        if cname:
            seen[(rt, cname)] = None
    return list(seen.keys())


def _record_container_entries(
    store: dict[tuple[str, str], _ContainerSpec],
    items: Sequence[str | tuple[str, str]],
) -> None:
    """Merge container specs into a runtime-aware deduplication map."""
    for rt, cname in _normalize_container_entries(items):
        store[(rt, cname)] = _ContainerSpec(cname, runtime_exe=rt)


def _extract_container_runtime_and_name(
    args_or_argv: str | Sequence[str],
) -> tuple[str, str] | None:
    """Extract ``(runtime_exe, container_name)`` from a ``docker``/``podman [container] run ... --name <cname>`` command."""
    if isinstance(args_or_argv, str):
        low = args_or_argv.lower()
        if not low or ("docker" not in low and "podman" not in low):
            return None
        try:
            tokens = shlex.split(args_or_argv)
        except ValueError:
            tokens = args_or_argv.split()
    else:
        tokens = [str(tok) for tok in args_or_argv]
    if not tokens:
        return None
    exe = os.path.basename(tokens[0]).lower()
    if exe not in ("docker", "podman"):
        return None

    idx = 1
    run_idx: int | None = None
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "run":
            run_idx = idx
            break
        if tok == "container":
            if idx + 1 < len(tokens) and tokens[idx + 1] == "run":
                run_idx = idx + 1
                break
            return None
        if tok.startswith("-") and "=" in tok:
            idx += 1
            continue
        if tok in _DOCKER_GLOBAL_VALUE_FLAGS:
            idx += 2
            continue
        if (
            len(tok) > 2
            and not tok.startswith("--")
            and f"-{tok[-1]}" in _DOCKER_GLOBAL_VALUE_FLAGS
            and all(ch in _DOCKER_GLOBAL_BOOL_SHORT_FLAGS for ch in tok[1:-1])
        ):
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return None

    if run_idx is None:
        return None

    j = run_idx + 1
    found_name: str | None = None
    while j < len(tokens):
        tok = tokens[j]
        if tok == "--":
            break
        if tok == "--name":
            if j + 1 < len(tokens):
                cname = tokens[j + 1].strip()
                if cname and not cname.startswith("-"):
                    found_name = cname
                    j += 2
                    continue
                return None
            return None
        if tok.startswith("--name="):
            cname = tok.split("=", 1)[1].strip()
            if cname and not cname.startswith("-"):
                found_name = cname
                j += 1
                continue
            return None
        if not tok.startswith("-"):
            # Reached positional IMAGE token; subsequent tokens belong to the inner container command.
            break
        if "=" in tok:
            j += 1
            continue
        if tok in _DOCKER_RUN_VALUE_FLAGS:
            j += 2
            continue
        if (
            len(tok) > 2
            and not tok.startswith("--")
            and f"-{tok[-1]}" in _DOCKER_RUN_VALUE_FLAGS
            and all(ch in {"d", "i", "t", "P", "q"} for ch in tok[1:-1])
        ):
            j += 2
            continue
        j += 1
    return (exe, found_name) if found_name is not None else None


def _extract_docker_container_name(args_str: str) -> str | None:
    """Extract container name from a ``docker``/``podman [container] run ... --name <cname>`` command line."""
    parsed = _extract_container_runtime_and_name(args_str)
    return parsed[1] if parsed is not None else None


def _sample_docker_containers_cpu_pct(
    container_names: Sequence[str | tuple[str, str]],
    *,
    runtime_exe: str = "docker",
    timeout: float = 2.5,
) -> tuple[float, float]:
    """Poll ``<runtime> stats --no-stream`` for container CPU % and return ``(max_cpu_pct, helper_cpu_sec)``."""
    pairs = _normalize_container_entries(container_names, default_runtime=runtime_exe)
    if not pairs:
        return 0.0, 0.0
    grouped: dict[str, list[str]] = {}
    for rt, cname in pairs:
        grouped.setdefault(rt, []).append(cname)
    max_pct = 0.0
    total_helper_cpu = 0.0
    for rt, names in grouped.items():
        rc, stdout, helper_cpu = _run_cmd_exact_rusage(
            [rt, "stats", "--no-stream", "--format", "{{.CPUPerc}}", *names],
            timeout=timeout,
        )
        total_helper_cpu += helper_cpu
        if rc != 0 or not stdout:
            continue
        for line in stdout.splitlines():
            tok = line.strip().rstrip("%").strip()
            if not tok:
                continue
            try:
                val = float(tok)
            except ValueError:
                continue
            if math.isfinite(val) and val > max_pct:
                max_pct = val
    return max_pct, total_helper_cpu


def _sample_gpu_utilization_pct(
    *,
    monitored_pids: set[int] | None = None,
    timeout: float = 2.0,
) -> tuple[float, float]:
    """Poll ``nvidia-smi`` for peak GPU compute utilization % scoped strictly to ``monitored_pids``.

    Returns ``(max_gpu_util_pct, helper_cpu_sec)``. Returns ``(-1.0, 0.0)`` when
    ``nvidia-smi`` is unavailable (e.g., macOS / CPU-only hosts / non-NVIDIA accelerators)
    so callers can distinguish "no GPU probe available" from "GPU genuinely idle at 0%".
    When ``monitored_pids`` is supplied on a multi-tenant GPU host, queries
    ``--query-compute-apps=pid,gpu_uuid`` and ``--query-gpu=uuid,utilization.gpu`` so
    utilization is aggregated strictly over GPU UUID(s) hosting ``monitored_pids``;
    fails closed to ``0.0`` if compute-app telemetry fails (``rc_apps != 0``) or no
    monitored PID holds an active GPU compute context.
    """
    if shutil.which("nvidia-smi") is None:
        return -1.0, 0.0
    total_helper_cpu = 0.0
    monitored_gpu_uuids: set[str] | None = None
    if monitored_pids is not None:
        if not monitored_pids:
            return 0.0, 0.0
        rc_apps, stdout_apps, apps_cpu = _run_cmd_exact_rusage(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ],
            timeout=timeout,
        )
        total_helper_cpu += apps_cpu
        if rc_apps != 0:
            # Fail closed: never leak foreign tenant GPU utilization when PID scoping fails.
            return 0.0, total_helper_cpu
        monitored_gpu_uuids = set()
        for line in (stdout_apps or "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            pid_tok, uuid_tok = parts[0], parts[1]
            if pid_tok.isdigit() and int(pid_tok) in monitored_pids and uuid_tok:
                monitored_gpu_uuids.add(uuid_tok)
        if not monitored_gpu_uuids:
            return 0.0, total_helper_cpu

        rc, stdout, helper_cpu = _run_cmd_exact_rusage(
            [
                "nvidia-smi",
                "--query-gpu=uuid,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=timeout,
        )
        total_helper_cpu += helper_cpu
        if rc != 0 or not stdout:
            return -1.0, total_helper_cpu
        max_pct = 0.0
        parsed_any = False
        for line in stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            gpu_uuid, util_tok = parts[0], parts[1].rstrip("%").strip()
            if gpu_uuid not in monitored_gpu_uuids or not util_tok:
                continue
            try:
                val = float(util_tok)
            except ValueError:
                continue
            if math.isfinite(val):
                parsed_any = True
                if val > max_pct:
                    max_pct = val
        return (max_pct if parsed_any else 0.0), total_helper_cpu

    rc, stdout, helper_cpu = _run_cmd_exact_rusage(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=timeout,
    )
    total_helper_cpu += helper_cpu
    if rc != 0 or not stdout:
        return -1.0, total_helper_cpu
    max_pct = 0.0
    parsed_any = False
    for line in stdout.splitlines():
        tok = line.strip().rstrip("%").strip()
        if not tok:
            continue
        try:
            val = float(tok)
        except ValueError:
            continue
        if math.isfinite(val):
            parsed_any = True
            if val > max_pct:
                max_pct = val
    return (max_pct if parsed_any else -1.0), total_helper_cpu


def _reap_docker_containers(
    container_names: Sequence[str | tuple[str, str]],
    *,
    runtime_exe: str = "docker",
    timeout: float = 5.0,
) -> None:
    """Force-remove orphaned Docker/Podman containers cleanly (``<runtime> rm -f``)."""
    for rt, cname in _normalize_container_entries(container_names, default_runtime=runtime_exe):
        with contextlib.suppress(Exception):
            _run_cmd_exact_rusage([rt, "rm", "-f", cname], timeout=timeout)


def _sample_process_tree_ps(
    root_pid: int,
    *,
    include_root: bool = False,
    exclude_pids: set[int] | None = None,
) -> tuple[float, list[tuple[int, int]], list[str], float]:
    """Query ``ps -eo pid=,ppid=,pgid=,time=,args=`` for ``root_pid`` and descendants.

    Excludes ``exclude_pids`` from BOTH ``desc_cpu`` and ``selected`` (and skips their
    pre-existing subtrees). Also detects ``docker run --name <cname>`` descendants and
    measures exact ``ps`` child CPU via ``os.wait4``.

    Returns ``(cumulative_cpu_sec, [(pid, pgid), ...], docker_containers, ps_cpu_overhead_sec)``.
    """
    rc, stdout, ps_cpu = _run_cmd_exact_rusage(
        ["ps", "-eo", "pid=,ppid=,pgid=,time=,args="],
        timeout=2.0,
    )
    if rc != 0 or not stdout:
        return 0.0, [], [], ps_cpu

    excluded = exclude_pids or set()
    children_by_ppid: dict[int, list[int]] = {}
    info_by_pid: dict[int, tuple[int, float, str]] = {}
    for line in stdout.splitlines():
        tokens = line.split(None, 4)
        if len(tokens) < 4:
            continue
        try:
            pid = int(tokens[0])
            ppid = int(tokens[1])
            pgid = int(tokens[2])
            cpu_s = _parse_ps_time_to_sec(tokens[3])
        except ValueError:
            continue
        args_s = tokens[4].strip() if len(tokens) >= 5 else ""
        info_by_pid[pid] = (pgid, cpu_s, args_s)
        children_by_ppid.setdefault(ppid, []).append(pid)

    visited: set[int] = set()
    queue: deque[int] = deque([root_pid])
    visited.add(root_pid)
    selected: list[tuple[int, int]] = []
    docker_containers: list[str] = []
    seen_cnames: set[tuple[str, str]] = set()
    total_cpu = 0.0

    def _record_pid(pid_val: int) -> None:
        nonlocal total_cpu
        if pid_val not in info_by_pid:
            return
        pgid_v, cpu_v, args_v = info_by_pid[pid_val]
        selected.append((pid_val, pgid_v))
        total_cpu += cpu_v
        parsed = _extract_container_runtime_and_name(args_v)
        if parsed is not None and parsed not in seen_cnames:
            seen_cnames.add(parsed)
            docker_containers.append(_ContainerSpec(parsed[1], runtime_exe=parsed[0]))

    if include_root and root_pid not in excluded:
        _record_pid(root_pid)

    while queue:
        curr = queue.popleft()
        for child_pid in children_by_ppid.get(curr, ()):
            if child_pid in visited or child_pid in excluded:
                continue
            visited.add(child_pid)
            queue.append(child_pid)
            _record_pid(child_pid)

    return total_cpu, selected, docker_containers, ps_cpu


def _sample_cumulative_cpu_and_descendants(
    root_pid: int,
    baseline_pids: set[int],
    *,
    watchdog_thread_cpu: float = 0.0,
    helper_child_overhead_acc: float = 0.0,
) -> tuple[float, list[tuple[int, int]], list[str], float, float]:
    """Return ``(net_solver_cpu_sec, new_descendants, docker_containers, docker_cpu_pct, helper_cpu_delta)``.

    Subtracts BOTH the watchdog thread's own CPU time (``time.thread_time()``) AND the
    exact ``os.wait4``-measured CPU time of watchdog helper calls (``ps``, ``docker stats``),
    and excludes ``baseline_pids`` from ``desc_cpu`` as well as ``new_descendants``.
    """
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_cpu = float(ru_self.ru_utime + ru_self.ru_stime) - float(watchdog_thread_cpu)
    reaped_child_cpu = float(ru_child.ru_utime + ru_child.ru_stime) - float(helper_child_overhead_acc)
    desc_cpu, new_desc, docker_containers, ps_cpu = _sample_process_tree_ps(
        root_pid,
        include_root=False,
        exclude_pids=baseline_pids,
    )
    docker_cpu_pct, docker_stats_cpu = _sample_docker_containers_cpu_pct(docker_containers)
    helper_cpu_delta = ps_cpu + docker_stats_cpu
    net_cpu = max(0.0, self_cpu) + max(0.0, reaped_child_cpu) + desc_cpu
    return net_cpu, new_desc, docker_containers, docker_cpu_pct, helper_cpu_delta


def _terminate_process_tree(
    descendants: list[tuple[int, int]],
    own_pgid: int,
    *,
    docker_containers: Sequence[str | tuple[str, str]] = (),
    grace_sec: float = 0.5,
) -> None:
    """Cleanly SIGTERM then SIGKILL descendant process groups/PIDs and force-remove Docker containers."""
    if docker_containers:
        _reap_docker_containers(docker_containers)
    if not descendants:
        return
    foreign_pgids: set[int] = set()
    same_group_pids: set[int] = set()
    for pid, pgid in descendants:
        if pid <= 0 or pid == os.getpid():
            continue
        if pgid > 0 and pgid != own_pgid:
            foreign_pgids.add(pgid)
        else:
            same_group_pids.add(pid)

    sent_any = False
    for pgid in sorted(foreign_pgids):
        try:
            os.killpg(pgid, signal.SIGTERM)
            sent_any = True
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for pid in sorted(same_group_pids, reverse=True):
        try:
            os.kill(pid, signal.SIGTERM)
            sent_any = True
        except (ProcessLookupError, PermissionError, OSError):
            pass

    if sent_any and grace_sec > 0.0:
        time.sleep(min(float(grace_sec), 2.0))

    for pgid in sorted(foreign_pgids):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)
    for pid in sorted(same_group_pids, reverse=True):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, signal.SIGKILL)


def _inject_async_exception(thread_id: int, exc_type: type[BaseException]) -> bool:
    """Raise ``exc_type`` asynchronously in Python thread ``thread_id`` (stdlib ctypes)."""
    try:
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread_id),
            ctypes.py_object(exc_type),
        )
        if res > 1:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), None)
            return False
        return res == 1
    except Exception:
        return False


def get_active_watchdog_limits() -> tuple[float, float, LivenessMode]:
    """Return active thread/context-local ``(timeout_sec, stall_timeout_sec, liveness_mode)``."""
    ctx_t = _ACTIVE_TIMEOUT_SEC.get()
    if ctx_t is None:
        env_t = os.environ.get("EVALPIPE_SOLVER_TIMEOUT_SEC")
        ctx_t = float(env_t) if env_t is not None else DEFAULT_TIMEOUT_SEC

    ctx_s = _ACTIVE_STALL_TIMEOUT_SEC.get()
    if ctx_s is None:
        env_s = os.environ.get("EVALPIPE_STALL_TIMEOUT_SEC")
        ctx_s = float(env_s) if env_s is not None else DEFAULT_STALL_TIMEOUT_SEC

    ctx_mode = _ACTIVE_LIVENESS_MODE.get() or "cpu_progress"
    return ctx_t, ctx_s, ctx_mode


def _validate_watchdog_float(
    val: Any,
    name: str,
    *,
    strict_positive: bool = False,
) -> float:
    """Strictly validate a finite real non-bool watchdog duration parameter."""
    return validate_finite_float(val, name, min_value=0.0, strict_low=strict_positive)


def run_monitored_subprocess(
    cmd: Sequence[str] | str,
    *,
    timeout_sec: float | None = None,
    stall_timeout_sec: float | None = None,
    liveness_mode: LivenessMode | None = None,
    poll_interval_sec: float = DEFAULT_WATCHDOG_POLL_SEC,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    input: str | bytes | None = None,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
    **popen_kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run an external command in its own session with CPU-progress or wall-clock monitoring.

    Inherits thread-safe context-local watchdog limits (or ``EVALPIPE_SOLVER_TIMEOUT_SEC``
    / ``EVALPIPE_STALL_TIMEOUT_SEC`` from ``os.environ``) when explicit arguments are
    ``None``. When ``liveness_mode == "wall_clock"``, skips 0%-CPU stall termination
    (for remote QPU / cloud hardware queues) while still enforcing ``timeout_sec``.
    Kills the entire process group cleanly on stall or compute ceiling with zero
    orphaned process trees or Docker containers.
    """
    active_t, active_s, active_mode = get_active_watchdog_limits()
    eff_poll_base = _validate_watchdog_float(poll_interval_sec, "poll_interval_sec", strict_positive=True)
    eff_timeout = _validate_watchdog_float(
        active_t if timeout_sec is None else timeout_sec,
        "timeout_sec",
        strict_positive=False,
    )
    eff_stall = _validate_watchdog_float(
        active_s if stall_timeout_sec is None else stall_timeout_sec,
        "stall_timeout_sec",
        strict_positive=False,
    )
    eff_mode: LivenessMode = active_mode if liveness_mode is None else liveness_mode

    if eff_mode not in _VALID_LIVENESS_MODES:
        raise ValueError(f"Invalid liveness_mode '{eff_mode}'. Expected one of {_VALID_LIVENESS_MODES}.")

    child_env = dict(os.environ) if env is None else dict(env)
    child_env["EVALPIPE_SOLVER_TIMEOUT_SEC"] = str(eff_timeout)
    child_env["EVALPIPE_STALL_TIMEOUT_SEC"] = str(eff_stall)

    if capture_output:
        popen_kwargs.setdefault("stdout", subprocess.PIPE)
        popen_kwargs.setdefault("stderr", subprocess.PIPE)
    if input is not None:
        popen_kwargs.setdefault("stdin", subprocess.PIPE)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=child_env,
        text=text,
        start_new_session=True,
        **popen_kwargs,
    )
    monitor_ceiling = eff_timeout > 0.0 and math.isfinite(eff_timeout)
    monitor_stall = eff_mode in ("cpu_progress", "gpu_simulator") and eff_stall > 0.0 and math.isfinite(eff_stall)
    active_limits = [v for v, enabled in ((eff_timeout, monitor_ceiling), (eff_stall, monitor_stall)) if enabled]
    step = min(eff_poll_base, max(0.05, min(active_limits) / 4.0)) if active_limits else eff_poll_base
    start_t = time.perf_counter()
    last_progress_t = start_t
    max_cpu = 0.0
    first_comm = True
    stdout_val: Any = None
    stderr_val: Any = None
    seen_docker_containers: dict[tuple[str, str], _ContainerSpec] = {}
    parsed_root = _extract_container_runtime_and_name(cmd)
    if parsed_root is not None:
        _record_container_entries(seen_docker_containers, [parsed_root])

    def _kill_pg() -> None:
        if seen_docker_containers:
            _reap_docker_containers([seen_docker_containers[k] for k in sorted(seen_docker_containers)])
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)

    try:
        while True:
            try:
                if first_comm:
                    first_comm = False
                    stdout_val, stderr_val = proc.communicate(input=input, timeout=step)
                else:
                    stdout_val, stderr_val = proc.communicate(timeout=step)
                break
            except subprocess.TimeoutExpired:
                now = time.perf_counter()
                if monitor_stall:
                    cpu_s, desc_tree, docker_cnames, _ = _sample_process_tree_ps(proc.pid, include_root=True)
                    _record_container_entries(seen_docker_containers, docker_cnames)
                    docker_cpu_pct, _ = _sample_docker_containers_cpu_pct(
                        [seen_docker_containers[k] for k in sorted(seen_docker_containers)]
                    )
                    if cpu_s - max_cpu >= 0.005:
                        max_cpu = cpu_s
                        last_progress_t = now
                    elif docker_cpu_pct >= 0.5:
                        last_progress_t = now
                    elif eff_mode == "gpu_simulator":
                        monitored = {proc.pid} | {pid for pid, _ in desc_tree}
                        gpu_pct, _ = _sample_gpu_utilization_pct(monitored_pids=monitored)
                        if gpu_pct >= 1.0 or gpu_pct < 0.0:
                            last_progress_t = now
                if monitor_ceiling and (now - start_t) >= eff_timeout:
                    _kill_pg()
                    raise SolverComputeCeilingError(
                        f"Subprocess exceeded compute ceiling timeout_sec={eff_timeout:.1f}s "
                        f"(elapsed={now - start_t:.2f}s, cpu={max_cpu:.2f}s)"
                    ) from None
                if monitor_stall and (now - last_progress_t) >= eff_stall:
                    _kill_pg()
                    raise SolverStallError(
                        f"Subprocess stalled with zero CPU progress for {now - last_progress_t:.2f}s "
                        f"(stall_timeout_sec={eff_stall:.1f}s, cpu={max_cpu:.2f}s)"
                    ) from None
    except BaseException:
        if proc.poll() is None:
            _kill_pg()
        raise
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError, ValueError):
                    pipe.close()

    completed = subprocess.CompletedProcess(cmd, int(proc.returncode), stdout_val, stderr_val)
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, cmd, output=stdout_val, stderr=stderr_val)
    return completed


def run_solver_with_watchdog(
    solver: AllostericSolver,
    structure: CleanedStructure,
    graph: GraphBundle,
    ortho_keys: list[str],
    *,
    seed: int,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    liveness_mode: LivenessMode | None = None,
    poll_interval_sec: float = DEFAULT_WATCHDOG_POLL_SEC,
) -> SolverOutput:
    """Invoke ``solver.solve(...)`` under the liveness & compute-ceiling watchdog (Protocol v3.5).

    - Propagates timeout, stall, and liveness settings via thread-safe ``contextvars``
      (zero global ``os.environ`` mutation race across concurrent threads).
    - Works identically on the main thread AND off the main thread.
    - In ``liveness_mode="cpu_progress"`` (default): kills on zero cumulative
      process+descendant CPU/Docker progress for ``stall_timeout_sec``
      (``SolverStallError``) OR exceeding ``timeout_sec`` (``SolverComputeCeilingError``);
      never polls ``nvidia-smi``.
    - In ``liveness_mode="gpu_simulator"`` (CUDA / MPS / statevector / tensor-network
      simulators): polls GPU compute utilization via ``nvidia-smi`` alongside CPU/Docker
      progress; if no GPU telemetry tool is installed on the host, enforces ``timeout_sec``
      without falsely killing host-idle accelerator kernels.
    - In ``liveness_mode="wall_clock"`` (remote QPU / cloud hardware queues): skips
      local 0%-CPU stall termination while still enforcing the ``timeout_sec`` ceiling.
    """
    timeout_sec = _validate_watchdog_float(timeout_sec, "timeout_sec", strict_positive=False)
    stall_timeout_sec = _validate_watchdog_float(stall_timeout_sec, "stall_timeout_sec", strict_positive=False)
    poll_interval_sec = _validate_watchdog_float(poll_interval_sec, "poll_interval_sec", strict_positive=True)
    eff_mode: LivenessMode = (
        liveness_mode
        if liveness_mode is not None
        else getattr(getattr(solver, "metadata", None), "liveness_mode", "cpu_progress")
    )
    if eff_mode not in _VALID_LIVENESS_MODES:
        raise ValueError(f"Invalid liveness_mode '{eff_mode}'. Expected one of {_VALID_LIVENESS_MODES}.")

    tok_t = _ACTIVE_TIMEOUT_SEC.set(float(timeout_sec))
    tok_s = _ACTIVE_STALL_TIMEOUT_SEC.set(float(stall_timeout_sec))
    tok_m = _ACTIVE_LIVENESS_MODE.set(eff_mode)

    monitor_ceiling = timeout_sec > 0.0 and math.isfinite(timeout_sec)
    monitor_stall = (
        eff_mode in ("cpu_progress", "gpu_simulator") and stall_timeout_sec > 0.0 and math.isfinite(stall_timeout_sec)
    )
    if not monitor_ceiling and not monitor_stall:
        try:
            return solver.solve(structure, graph, ortho_keys, seed=seed)
        finally:
            _ACTIVE_TIMEOUT_SEC.reset(tok_t)
            _ACTIVE_STALL_TIMEOUT_SEC.reset(tok_s)
            _ACTIVE_LIVENESS_MODE.reset(tok_m)

    own_pid = os.getpid()
    own_pgid = os.getpgrp()
    worker_tid = threading.get_ident()
    is_main = threading.current_thread() is threading.main_thread()
    use_sigalrm = is_main and hasattr(signal, "SIGALRM")

    _, baseline_desc, _, _ = _sample_process_tree_ps(own_pid, include_root=False)
    baseline_pids = {pid for pid, _ in baseline_desc}
    ru_s_init = resource.getrusage(resource.RUSAGE_SELF)
    ru_c_init = resource.getrusage(resource.RUSAGE_CHILDREN)
    initial_cpu = float(ru_s_init.ru_utime + ru_s_init.ru_stime + ru_c_init.ru_utime + ru_c_init.ru_stime)

    done_event = threading.Event()
    abort_reason: list[str | None] = [None]
    abort_msg: list[str] = [""]

    prev_handler: Any = None
    sigalrm_acquired = False
    if use_sigalrm:
        sigalrm_acquired = _SIGALRM_LOCK.acquire(blocking=False)
        if sigalrm_acquired:

            def _watchdog_alarm_handler(_signum: int, _frame: Any) -> None:
                if abort_reason[0] == "stall":
                    raise SolverStallError(abort_msg[0])
                raise SolverComputeCeilingError(
                    abort_msg[0] or f"Solver exceeded compute ceiling timeout_sec={timeout_sec:.1f}s"
                )

            prev_handler = signal.signal(signal.SIGALRM, _watchdog_alarm_handler)
        else:
            use_sigalrm = False

    active_limits = [
        v for v, enabled in ((timeout_sec, monitor_ceiling), (stall_timeout_sec, monitor_stall)) if enabled
    ]
    eff_poll = min(float(poll_interval_sec), max(0.05, min(active_limits) / 4.0))
    start_t = time.perf_counter()

    def _watchdog_loop() -> None:
        max_cpu = initial_cpu
        last_progress_t = start_t
        helper_ovh_acc = 0.0
        seen_docker_containers: dict[tuple[str, str], _ContainerSpec] = {}
        wt_t0 = time.thread_time()
        min_cpu_delta = 0.01
        while not done_event.wait(eff_poll):
            now = time.perf_counter()
            new_desc: list[tuple[int, int]] = []
            if monitor_stall:
                wt_cpu = max(0.0, time.thread_time() - wt_t0)
                cpu_now, new_desc, docker_cnames, docker_cpu_pct, helper_delta = _sample_cumulative_cpu_and_descendants(
                    own_pid,
                    baseline_pids,
                    watchdog_thread_cpu=wt_cpu,
                    helper_child_overhead_acc=helper_ovh_acc,
                )
                helper_ovh_acc += helper_delta
                _record_container_entries(seen_docker_containers, docker_cnames)
                if cpu_now - max_cpu >= min_cpu_delta:
                    max_cpu = cpu_now
                    last_progress_t = now
                elif docker_cpu_pct >= 0.5:
                    last_progress_t = now
                elif eff_mode == "gpu_simulator":
                    monitored = {own_pid} | {pid for pid, _ in new_desc}
                    gpu_pct, gpu_helper_cpu = _sample_gpu_utilization_pct(monitored_pids=monitored)
                    helper_ovh_acc += gpu_helper_cpu
                    if gpu_pct >= 1.0 or gpu_pct < 0.0:
                        last_progress_t = now

            reason: str | None = None
            msg = ""
            if monitor_ceiling and (now - start_t) >= float(timeout_sec):
                reason = "ceiling"
                msg = (
                    f"Solver exceeded compute ceiling timeout_sec={timeout_sec:.1f}s "
                    f"(elapsed={now - start_t:.2f}s, cpu_delta={max_cpu - initial_cpu:.2f}s)"
                )
            elif monitor_stall and (now - last_progress_t) >= float(stall_timeout_sec):
                reason = "stall"
                msg = (
                    f"Solver stalled with zero CPU progress for {now - last_progress_t:.2f}s "
                    f"(stall_timeout_sec={stall_timeout_sec:.1f}s, cpu_delta={max_cpu - initial_cpu:.2f}s)"
                )

            if reason is not None:
                abort_reason[0] = reason
                abort_msg[0] = msg
                exc_cls = SolverStallError if reason == "stall" else SolverComputeCeilingError
                if not new_desc:
                    _, new_desc, rem_cnames_init, _ = _sample_process_tree_ps(
                        own_pid,
                        include_root=False,
                        exclude_pids=baseline_pids,
                    )
                    _record_container_entries(seen_docker_containers, rem_cnames_init)
                _terminate_process_tree(
                    new_desc,
                    own_pgid,
                    docker_containers=[seen_docker_containers[k] for k in sorted(seen_docker_containers)],
                    grace_sec=0.3,
                )
                for _attempt in range(20):
                    if done_event.is_set():
                        break
                    if use_sigalrm:
                        with contextlib.suppress(OSError):
                            os.kill(own_pid, signal.SIGALRM)
                    else:
                        _inject_async_exception(worker_tid, exc_cls)
                    if done_event.wait(0.1):
                        break
                    _, rem_new, rem_cnames, _ = _sample_process_tree_ps(
                        own_pid,
                        include_root=False,
                        exclude_pids=baseline_pids,
                    )
                    _record_container_entries(seen_docker_containers, rem_cnames)
                    if rem_new or rem_cnames:
                        _terminate_process_tree(
                            rem_new,
                            own_pgid,
                            docker_containers=rem_cnames,
                            grace_sec=0.1,
                        )
                return

    watcher = threading.Thread(target=_watchdog_loop, name="evalpipe-watchdog", daemon=True)
    watcher.start()
    try:
        result = solver.solve(structure, graph, ortho_keys, seed=seed)
        if abort_reason[0] == "stall":
            raise SolverStallError(abort_msg[0])
        if abort_reason[0] == "ceiling":
            raise SolverComputeCeilingError(abort_msg[0])
        return result
    except BaseException:
        if abort_reason[0] == "stall":
            raise SolverStallError(abort_msg[0]) from None
        if abort_reason[0] == "ceiling":
            raise SolverComputeCeilingError(abort_msg[0]) from None
        raise
    finally:
        done_event.set()
        watcher.join(timeout=2.0)
        if use_sigalrm and prev_handler is not None:
            signal.signal(signal.SIGALRM, prev_handler)
        if sigalrm_acquired:
            _SIGALRM_LOCK.release()
        _ACTIVE_TIMEOUT_SEC.reset(tok_t)
        _ACTIVE_STALL_TIMEOUT_SEC.reset(tok_s)
        _ACTIVE_LIVENESS_MODE.reset(tok_m)
