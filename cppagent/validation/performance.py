"""Performance measurements and the speed goal (a PERFORMANCE check with min_speedup)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from cppagent.validation.harness import ValidationSpec


class PerformanceResult(BaseModel):
    runtime_ms: float
    """Wall time of the fastest timed run (after the warm-up run)."""
    iterations: int
    stdev_ms: float | None = None
    mean_ms: float | None = None
    samples_ms: list[float] = Field(default_factory=list)
    stderr: str = ""
    """The tail of the last run's stderr: a program's own timing/profile report, if it prints one."""
    metric_value: float | None = None
    """With a stderr metric: the smallest number the program reported over the timed runs."""
    metric_samples: list[float] = Field(default_factory=list)
    metric_error: str | None = None
    """Why a stderr metric could not be read, e.g. the line is missing."""

    def value(self, metric: dict | None) -> float | None:
        """What the speed goal compares: the metric's number with a stderr metric, else wall time."""
        return self.metric_value if metric else self.runtime_ms

    def spread(self, metric: dict | None = None) -> float:
        """How much the timed runs varied (max - min), in the unit of `value`."""
        samples = self.metric_samples if metric else self.samples_ms
        return (max(samples) - min(samples)) if len(samples) > 1 else 0.0


NOISE_FLOOR = 0.03
"""Two measurements closer than 3% are the same speed."""


def noise_margin(result: PerformanceResult, metric: dict | None = None) -> float:
    """The relative difference below which `result` is not faster or slower than another
    measurement: at least NOISE_FLOOR, or twice its own spread."""
    value = result.value(metric)
    if not value:
        return NOISE_FLOOR
    return max(NOISE_FLOOR, 2 * result.spread(metric) / value)


def clearly_faster(new_ms: float | None, old_ms: float | None, margin: float = NOISE_FLOOR) -> bool:
    """Whether `new_ms` beats `old_ms` by more than the noise margin."""
    if new_ms is None:
        return False
    return old_ms is None or new_ms < old_ms * (1 - margin)


@dataclass(slots=True)
class PerformanceOutcome:
    passed: bool
    detail: str


def evaluate_performance(spec: "ValidationSpec", current: PerformanceResult, baseline: PerformanceResult | None = None) -> PerformanceOutcome:
    """The speed goal: spec.config["min_speedup"], baseline / current, on spec.config["metric"]
    ({"stderr": regex}: the number the program prints, else wall time), with `baseline` the
    program as it was before the stage's first attempt (the harness passes
    state.first_measurements). A baseline without the metric's number is compared on wall time."""
    min_speedup = spec.config.get("min_speedup")
    if min_speedup is None:
        return PerformanceOutcome(False, "malformed performance check: min_speedup is not set")
    if baseline is None:
        return PerformanceOutcome(False, "no baseline measurement to compare against: the program did not build and run before the first attempt")
    metric = spec.config.get("metric")
    if metric and current.metric_value is None:
        return PerformanceOutcome(False, (current.metric_error or "the metric was not printed") + "; the speed goal is measured on that number, so print it on every run.")
    if metric and baseline.metric_value is not None:
        before, now, unit = baseline.metric_value, current.metric_value, f"the program's own `{metric['stderr']}` number"
    else:
        before, now, unit = baseline.runtime_ms, current.runtime_ms, "wall time of the whole program"
        if metric:
            unit += " (the baseline program did not print the metric)"
    speedup = before / now if now and now > 0 else float("inf")
    times = f"baseline {before:.1f} ms, now {now:.1f} ms ({unit}, fastest of {current.iterations} runs, measured by the agent)"
    goal = float(min_speedup)
    if goal <= 1:  # "no slower": a program of the same speed passes despite measurement noise
        goal /= 1 + NOISE_FLOOR
    if speedup < goal:
        return PerformanceOutcome(False, f"speedup {speedup:.2f}x is below the goal of {float(min_speedup):g}x: {times}. The output is correct; make the program faster.")
    return PerformanceOutcome(True, f"speedup {speedup:.2f}x reaches the goal of {float(min_speedup):g}x: {times}")
