"""cppagent — a recursive, LLM-driven framework for C++ code generation, repair, and
optimization, built on top of cpplib and LiteLLM."""

from cppagent.agent import RecursiveCodeAgent
from cppagent.cache.disk import DiskCache
from cppagent.cache.memory import MemoryCache
from cppagent.llm.lm import LM
from cppagent.llm.models import ModelRegistry, Role
from cppagent.plan import Plan, SubtaskSpec
from cppagent.project.cpp_project import CPPProject
from cppagent.project.patch import Patch
from cppagent.prompts.registry import PromptRegistry
from cppagent.result import TaskResult, ValidationResult
from cppagent.state import ExecutionState
from cppagent.task import Task, TaskType
from cppagent.toolagent import AgentConfig, AgentHooks, ToolAgent
from cppagent.trace.tracer import JsonlTracer, NullTracer
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.compile import CompileResult
from cppagent.validation.harness import ValidationSpec, ValidationType
from cppagent.validation.performance import PerformanceResult

__all__ = [
    "RecursiveCodeAgent",
    "ToolAgent",
    "AgentConfig",
    "AgentHooks",
    "CPPProject",
    "ModelRegistry",
    "LM",
    "Role",
    "DiskCache",
    "MemoryCache",
    "JsonlTracer",
    "NullTracer",
    "PromptRegistry",
    "Task",
    "TaskType",
    "Plan",
    "SubtaskSpec",
    "Patch",
    "TaskResult",
    "ValidationResult",
    "ValidationSpec",
    "ValidationType",
    "ComparisonSpec",
    "ComparisonMode",
    "CompileResult",
    "PerformanceResult",
    "ExecutionState",
]
