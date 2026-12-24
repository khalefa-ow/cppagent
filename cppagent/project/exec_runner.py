"""Running programs and timing them (cpplib cannot run anything). The binary comes from an
explicit binary_path or target_name (build/<target_name>); CMake files are not parsed."""

from __future__ import annotations

import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from cppagent.validation.performance import PerformanceResult


@dataclass(slots=True)
class ExecResult:
    success: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


def resolve_binary_path(root_dir: str, *, binary_path: str | None = None, target_name: str | None = None) -> str:
    if binary_path:
        p = Path(binary_path)
        return str(p) if p.is_absolute() else str(Path(root_dir) / binary_path)
    if target_name:
        return str(Path(root_dir) / "build" / target_name)
    raise ValueError("run requires task.inputs['binary_path'] or task.inputs['target_name']")


def binary_from(root_dir: str, inputs: dict) -> str:
    """resolve_binary_path for the binary_path / target_name keys of task inputs or tool args."""
    return resolve_binary_path(root_dir, binary_path=inputs.get("binary_path"), target_name=inputs.get("target_name"))


DEFAULT_RUN_TIMEOUT = 30.0
MIN_RATIO_TIMEOUT = 5.0
"""Floor for a timeout_ratio limit, so a naive run of a few milliseconds does not leave no room at all."""


def timeout_from(inputs: dict, naive_seconds: float | None = None) -> float:
    """Seconds a run may take: timeout_ratio times the naive (first) run when both are known (at
    least MIN_RATIO_TIMEOUT), else inputs["timeout"] (which so limits the naive run), else the default."""
    ratio = inputs.get("timeout_ratio")
    if ratio and naive_seconds:
        return max(float(ratio) * naive_seconds, MIN_RATIO_TIMEOUT)
    return float(inputs.get("timeout") or DEFAULT_RUN_TIMEOUT)


_SIGNAL_HINTS = {
    "SIGSEGV": "segmentation fault: an invalid memory access, e.g. an out-of-bounds vector/array index, "
    "a read or write past the end of a buffer, or a dangling pointer",
    "SIGBUS": "bus error: a misaligned or invalid memory access",
    "SIGFPE": "arithmetic error, e.g. an integer division or modulo by zero",
    "SIGABRT": "aborted, e.g. a failed assert, an uncaught exception or a corrupted heap",
    "SIGILL": "illegal instruction, e.g. code built for a CPU feature this machine lacks",
    "SIGKILL": "killed from outside, often by the out-of-memory killer",
}


def describe_exit(exit_code: int | None) -> str:
    """Why a run that did not time out failed; a negative code is the killing signal, named
    with what it usually means (a bare "-11" tells a model nothing)."""
    if exit_code is None:
        return "could not be started"
    if exit_code >= 0:
        return f"exited with code {exit_code}"
    try:
        import signal

        name = signal.Signals(-exit_code).name
    except (ValueError, ImportError):
        return f"was killed by signal {-exit_code}"
    hint = _SIGNAL_HINTS.get(name)
    return f"crashed: killed by {name}" + (f" ({hint}); any output it wrote before the crash may be lost" if hint else "")


def run_binary(binary_path: str, args: list[str] | None = None, timeout: float = DEFAULT_RUN_TIMEOUT, cwd: str | None = None) -> ExecResult:
    try:
        result = subprocess.run([binary_path, *(args or [])], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return ExecResult(success=result.returncode == 0, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except subprocess.TimeoutExpired as exc:
        text = lambda b: b.decode() if isinstance(b, bytes) else (b or "")  # noqa: E731
        return ExecResult(success=False, exit_code=None, stdout=text(exc.stdout), stderr=text(exc.stderr), timed_out=True)
    except (FileNotFoundError, PermissionError) as exc:
        return ExecResult(success=False, exit_code=None, stdout="", stderr=str(exc))


MEASURED_STDERR_CHARS = 3000
"""How much of a measured run's stderr (its end, where a timing summary usually is) is kept."""


def metric_from(stderr: str, metric: dict | None) -> float | None:
    """The number a {"stderr": regex} metric captures from a run's stderr (the last match), or None."""
    if not metric or not metric.get("stderr"):
        return None
    matches = re.findall(metric["stderr"], stderr or "")
    if not matches:
        return None
    try:
        return float(matches[-1])
    except (TypeError, ValueError):
        return None


def measure_performance(binary_path: str, args: list[str] | None = None, iterations: int = 5, timeout: float = DEFAULT_RUN_TIMEOUT,
                        cwd: str | None = None, *, warmup: int = 1, metric: dict | None = None) -> PerformanceResult:
    """`warmup` untimed runs (the first run pays for a cold file cache), then `iterations`
    timed runs; runtime_ms is the FASTEST of them (the least disturbed one), with the mean and
    every sample kept. With `metric` ({"stderr": regex}) the program's own number is read from
    each timed run's stderr and the smallest is metric_value. RuntimeError if any run fails
    (timing a broken binary means nothing)."""
    durations_ms: list[float] = []
    values: list[float] = []
    stderr = ""
    for i in range(max(0, warmup) + max(1, iterations)):
        start = time.perf_counter()
        result = run_binary(binary_path, args, timeout=timeout, cwd=cwd)
        if not result.success:
            why = f"timed out after {timeout:g}s (raise inputs.timeout or inputs.timeout_ratio)" if result.timed_out else describe_exit(result.exit_code)
            detail = (result.stderr.strip() or result.stdout.strip())[:500]
            raise RuntimeError(f"binary failed during performance measurement: {why}" + (f": {detail}" if detail else ""))
        if i < warmup:
            continue
        durations_ms.append((time.perf_counter() - start) * 1000)
        stderr = result.stderr or ""
        if (value := metric_from(stderr, metric)) is not None:
            values.append(value)
    measured = len(durations_ms)
    complete = bool(values) and len(values) == measured
    return PerformanceResult(
        runtime_ms=min(durations_ms),
        mean_ms=statistics.mean(durations_ms),
        samples_ms=[round(d, 3) for d in durations_ms],
        iterations=measured,
        stdev_ms=statistics.stdev(durations_ms) if measured > 1 else None,
        stderr=stderr[-MEASURED_STDERR_CHARS:],
        metric_value=min(values) if complete else None,
        metric_samples=values,
        metric_error=None if not metric or complete else
        f"the program did not print a number matching `{metric['stderr']}` on stderr in every run ({len(values)} of {measured})",
    )



PROFILE_LINES = 15


def profile_hotspots(binary_path: str, args: list[str] | None = None, *, cwd: str | None = None, timeout: float = DEFAULT_RUN_TIMEOUT,
                     top: int = PROFILE_LINES) -> str:
    """The functions taking the most CPU samples in one run, from `perf record` / `perf report`;
    "" when perf is missing, not allowed (kernel.perf_event_paranoid) or the run fails, or
    when CPPAGENT_PROFILE=0. A hint for the optimizer, never an error."""
    import os

    if os.environ.get("CPPAGENT_PROFILE", "1") == "0" or shutil.which("perf") is None:
        return ""
    try:
        with tempfile.TemporaryDirectory(prefix="cppagent-perf-") as tmp:
            data = str(Path(tmp) / "perf.data")
            record = subprocess.run(["perf", "record", "-q", "-F", "999", "-o", data, "--", binary_path, *(args or [])],
                                    cwd=cwd, capture_output=True, text=True, timeout=timeout * 2 + 10)
            if record.returncode != 0 or not Path(data).exists():
                return ""
            report = subprocess.run(["perf", "report", "-i", data, "--stdio", "--no-children", "--sort", "symbol", "--percent-limit", "1", "-q"],
                                    capture_output=True, text=True, timeout=120)
            lines = [line.rstrip() for line in report.stdout.splitlines() if line.strip() and not line.lstrip().startswith("#")]
            return "\n".join(lines[:top])
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"profile: perf could not profile {binary_path} ({type(exc).__name__}: {exc})")
        return ""
