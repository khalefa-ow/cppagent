"""Trace event vocabulary.

Every event carries run_id + a hierarchical dotted task_id + a monotonic per-run seq
number, which together are enough to fully reconstruct the nested recursive execution
tree (a task's parent id is derivable by stripping the last ".N" segment) purely by
replaying one JSONL file in seq order — no separate index structure is needed.

Note: the originally-sketched event vocabulary used "run.start"/"run.result" both for the
whole agent run AND for "execute the compiled binary" as a task. Those are disambiguated
here as run.start/run.finish (agent run) vs run.exec_start/run.exec_result (binary
execution task) to keep a flat JSONL stream unambiguous.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class BaseEvent(BaseModel):
    ts: float = 0
    """Set by JsonlTracer at emit() time when left at 0."""
    run_id: str = ""
    """Set by JsonlTracer at emit() time."""
    task_id: str | None = None
    seq: int = 0
    """Assigned by the Tracer at emit() time — monotonic per run, total-orders events
    sharing the same timestamp."""


class RunStartEvent(BaseEvent):
    event: Literal["run.start"] = "run.start"
    root_task_id: str
    cache_mode: str


class RunFinishEvent(BaseEvent):
    event: Literal["run.finish"] = "run.finish"
    success: bool
    duration_ms: float
    usage: dict[str, int] = Field(default_factory=dict)
    """Run totals: calls, prompt_tokens, completion_tokens, total_tokens (spent on provider
    calls), cached_calls and cached_tokens (answers replayed from cache — tokens saved)."""
    usage_by_role: dict[str, dict[str, int]] = Field(default_factory=dict)
    """The same totals per LM role (planner, coder, repair, ...)."""


class TaskCreatedEvent(BaseEvent):
    event: Literal["task.created"] = "task.created"
    task_type: str
    description: str
    parent_id: str | None = None


class TaskStartEvent(BaseEvent):
    event: Literal["task.start"] = "task.start"


class TaskFinishEvent(BaseEvent):
    event: Literal["task.finish"] = "task.finish"
    success: bool
    from_cache: bool = False
    duration_ms: float | None = None


class PlanRequestEvent(BaseEvent):
    event: Literal["plan.request"] = "plan.request"


class PlanCreatedEvent(BaseEvent):
    event: Literal["plan.created"] = "plan.created"
    is_leaf: bool
    direct_tool: str | None = None
    num_subtasks: int = 0


class PlanValidatedEvent(BaseEvent):
    event: Literal["plan.validated"] = "plan.validated"
    problems: list[str] = Field(default_factory=list)


LLMAttempt = Literal["initial", "parse_repair", "continuation"]
"""Which HTTP call of a candidate an llm.* event describes: the candidate's first call, the
follow-up asking the model to fix output that failed schema validation, or one asking it to
continue a plain-text answer that was cut off at its output limit."""


class LLMRequestEvent(BaseEvent):
    """One per LM.complete() call ("initial"), plus one per schema-repair retry
    ("parse_repair"). `messages` is None when the LM was built with trace_content=False."""

    event: Literal["llm.request"] = "llm.request"
    model: str
    role: str
    n: int = 1
    prompt_hash: str = ""
    attempt: LLMAttempt = "initial"
    candidate_index: int | None = None
    """None for the initial request (shared by all n candidates); set for a parse_repair."""
    messages: list[dict[str, Any]] | None = None
    """The full message list sent. For a parse_repair, only the messages appended to the
    initial request (the failed reply and the repair instruction)."""
    edited: bool = False
    """True when an LLMGate reviewer changed the messages before they were sent."""
    tools: list[str] | None = None
    """Names of the tools offered to the model (LM.chat); None for a plain completion."""


class LLMResponseEvent(BaseEvent):
    """One per successful HTTP call — every candidate, and every parse_repair retry."""

    event: Literal["llm.response"] = "llm.response"
    model: str
    role: str = ""
    candidate_index: int = 0
    attempt: LLMAttempt = "initial"
    latency_ms: float | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    parse_ok: bool = True
    response_format: bool = False
    """Whether the provider accepted the structured-output response_format hint (False when
    none was requested, or when the call fell back to a plain request)."""
    response_text: str | None = None
    """The raw model output; None when the LM was built with trace_content=False."""
    edited: bool = False
    """True when an LLMGate reviewer changed the output before the agent used it;
    response_text is then the edited text."""
    original_response_text: str | None = None
    """What the model actually returned, when edited (None otherwise, or without trace_content)."""
    cached: bool = False
    """Replayed from the LM's answer cache: no provider call was made, and `usage` is what the
    answer originally cost (i.e. tokens saved, not spent)."""
    finish_reason: str | None = None
    """Why the model stopped: "stop", "tool_calls", or "length" when it hit its output-token
    limit and the text is cut off (None when the provider did not say, or for old cached answers)."""
    tool_calls: list[dict[str, str]] | None = None
    """The native tool calls of an LM.chat() answer, as {id, name, arguments}; None when there
    were none or without trace_content."""


class LLMErrorEvent(BaseEvent):
    """A failed LLM step. recovered=True means the LM worked around it (a response_format
    rejection retried as a plain call, or unparseable output sent for parse_repair);
    recovered=False means the error propagated to the caller."""

    event: Literal["llm.error"] = "llm.error"
    model: str
    role: str = ""
    candidate_index: int = 0
    attempt: LLMAttempt = "initial"
    stage: Literal["response_format", "completion", "parse", "truncated"]
    error_type: str
    error: str
    recovered: bool
    latency_ms: float | None = None


class ToolRequestEvent(BaseEvent):
    event: Literal["tool.request"] = "tool.request"
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResultEvent(BaseEvent):
    event: Literal["tool.result"] = "tool.result"
    tool: str
    success: bool = True
    output: str | None = None
    """What the tool returned to the model (ToolAgent only), clipped to TOOL_OUTPUT_TRACE_LIMIT."""


TOOL_OUTPUT_TRACE_LIMIT = 4000


class ToolDeniedEvent(BaseEvent):
    event: Literal["tool.denied"] = "tool.denied"
    tool: str


class PatchGeneratedEvent(BaseEvent):
    event: Literal["patch.generated"] = "patch.generated"
    file_path: str
    strategy: str
    candidate_index: int = 0


class OutputPlanEvent(BaseEvent):
    """An answer too long for one model call is written in parts (modules/split_output.py)."""

    event: Literal["output.plan"] = "output.plan"
    reason: str = ""
    files: list[str] = Field(default_factory=list)
    num_parts: int = 0


class OutputPartEvent(BaseEvent):
    """One part of a split answer was written (or, resplit, was cut off and split in two)."""

    event: Literal["output.part"] = "output.part"
    file_path: str
    functions: list[str] = Field(default_factory=list)
    first: bool = True
    """The part writes its file from the top; a later part is appended to it."""
    truncated: bool = False
    resplit: bool = False
    interface_changes: list[str] = Field(default_factory=list)


class PatchAppliedEvent(BaseEvent):
    event: Literal["patch.applied"] = "patch.applied"
    files: list[str] = Field(default_factory=list)
    candidate_index: int = 0
    selected: bool = True


class CompileStartEvent(BaseEvent):
    event: Literal["compile.start"] = "compile.start"


class CompileResultEvent(BaseEvent):
    event: Literal["compile.result"] = "compile.result"
    success: bool
    num_errors: int = 0


class ExecStartEvent(BaseEvent):
    event: Literal["run.exec_start"] = "run.exec_start"
    binary: str


class ExecResultEvent(BaseEvent):
    event: Literal["run.exec_result"] = "run.exec_result"
    success: bool
    exit_code: int | None = None
    stdout: str = ""
    """Truncated to EXEC_OUTPUT_TRACE_LIMIT characters."""
    stderr: str = ""
    timed_out: bool = False


EXEC_OUTPUT_TRACE_LIMIT = 8000


class ComparisonStartEvent(BaseEvent):
    event: Literal["comparison.start"] = "comparison.start"
    mode: str


class ComparisonResultEvent(BaseEvent):
    event: Literal["comparison.result"] = "comparison.result"
    passed: bool
    detail: str | None = None


class PerformanceMeasurementEvent(BaseEvent):
    event: Literal["performance.measurement"] = "performance.measurement"
    phase: str = "current"
    """e.g. "baseline" | "current" — distinguishes optimize_code's before/after measurements."""
    runtime_ms: float
    """Wall time of the fastest timed run."""
    iterations: int
    metric_value: float | None = None
    """With a stderr metric: the number the program reported (the fastest run's)."""


class ValidationStartEvent(BaseEvent):
    event: Literal["validation.start"] = "validation.start"
    num_specs: int = 0


class ValidationResultEvent(BaseEvent):
    event: Literal["validation.result"] = "validation.result"
    passed: bool
    results: list[dict[str, Any]] = Field(default_factory=list)
    """[{"type": ..., "passed": ..., "detail": ...}, ...] — one entry per ValidationSpec evaluated."""


class CacheHitEvent(BaseEvent):
    event: Literal["cache.hit"] = "cache.hit"
    scope: str
    key: str


class CacheMissEvent(BaseEvent):
    event: Literal["cache.miss"] = "cache.miss"
    scope: str
    key: str


class CacheStoreEvent(BaseEvent):
    event: Literal["cache.store"] = "cache.store"
    scope: str
    key: str


class RepairCreatedEvent(BaseEvent):
    event: Literal["repair.created"] = "repair.created"
    parent_task_id: str
    repair_task_id: str
    repair_type: str


class ProgramSavedEvent(BaseEvent):
    """An attempt's program was stored in .cppagent/programs/ (runtime/programs.py)."""

    event: Literal["program.saved"] = "program.saved"
    program: str
    success: bool
    attempt: int = 1
    hash: str = ""
    runtime_ms: float | None = None


class ProgramChosenEvent(BaseEvent):
    """A speed task picked the stored program it starts from (runtime/programs.py::choose_start)."""

    event: Literal["program.chosen"] = "program.chosen"
    program: str
    changed: bool = False
    """Whether the project's code was replaced by the chosen program."""
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    """{"program", "correct", "runtime_ms"} of every program that was judged."""


class OptimizationStartEvent(BaseEvent):
    event: Literal["optimization.start"] = "optimization.start"


class OptimizationResultEvent(BaseEvent):
    event: Literal["optimization.result"] = "optimization.result"
    success: bool
    baseline_ms: float | None = None
    final_ms: float | None = None
    duration_s: float | None = None  # wall-clock time of the whole optimization task

    @property
    def improved(self) -> bool:
        if self.baseline_ms is None or self.final_ms is None:
            return False
        return self.final_ms < self.baseline_ms


class AgentCompactEvent(BaseEvent):
    """ToolAgent replaced the older part of a conversation with a summary."""

    event: Literal["agent.compact"] = "agent.compact"
    tokens_before: int
    tokens_after: int
    messages_removed: int


class AgentPlanModeEvent(BaseEvent):
    """ToolAgent entered (active=True) or left plan mode; approved says how ExitPlanMode went."""

    event: Literal["agent.plan_mode"] = "agent.plan_mode"
    active: bool
    approved: bool | None = None
    plan_file: str | None = None
