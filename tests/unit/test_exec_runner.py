import pytest

from cppagent.project.exec_runner import measure_performance, resolve_binary_path, run_binary


def test_resolve_binary_path_explicit():
    assert resolve_binary_path("/root", binary_path="build/app") == "/root/build/app"
    assert resolve_binary_path("/root", binary_path="/abs/app") == "/abs/app"


def test_resolve_binary_path_target_name():
    assert resolve_binary_path("/root", target_name="tiny_app") == "/root/build/tiny_app"


def test_resolve_binary_path_requires_one_of():
    with pytest.raises(ValueError):
        resolve_binary_path("/root")


def test_run_binary_success():
    result = run_binary("/bin/echo", ["hello"])
    assert result.success
    assert result.exit_code == 0
    assert "hello" in result.stdout


def test_run_binary_nonzero_exit():
    result = run_binary("/usr/bin/false" if _exists("/usr/bin/false") else "/bin/sh", ["-c", "exit 1"])
    assert not result.success


def _exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()


def test_run_binary_missing_executable():
    result = run_binary("/definitely/not/a/real/binary")
    assert not result.success
    assert result.exit_code is None


def test_measure_performance_aggregates_runs():
    result = measure_performance("/bin/echo", ["hi"], iterations=3)
    assert result.iterations == 3
    assert result.runtime_ms >= 0
    assert result.stdev_ms is not None


def test_measure_performance_raises_on_failing_binary():
    with pytest.raises(RuntimeError):
        measure_performance("/definitely/not/a/real/binary", iterations=2)


def test_timeout_ratio_is_a_multiple_of_the_naive_run():
    from cppagent.project.exec_runner import MIN_RATIO_TIMEOUT, timeout_from

    inputs = {"timeout": 600, "timeout_ratio": 1.5}
    assert timeout_from(inputs) == 600  # no naive run yet: the absolute timeout limits it
    assert timeout_from(inputs, 100.0) == 150.0
    assert timeout_from(inputs, 0.01) == MIN_RATIO_TIMEOUT
    assert timeout_from({"timeout": 600}, 100.0) == 600  # no ratio: unchanged
