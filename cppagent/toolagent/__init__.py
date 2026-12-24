"""ToolAgent — a Claude-Code-style tool-calling agent with the same run(task) interface as
RecursiveCodeAgent and RLMCodeAgent (see cppagent/ToolAgentPlan.md)."""

from cppagent.toolagent.agent import ToolAgent, default_toolkit
from cppagent.toolagent.config import AgentConfig, AgentHooks
from cppagent.toolagent.cpp_toolkit import cpp_tools
from cppagent.toolagent.subagents import SUBAGENT_TYPES, agent_tool
from cppagent.toolagent.tools import AgentTool, ToolError, core_tools

__all__ = [
    "ToolAgent",
    "AgentConfig",
    "AgentHooks",
    "AgentTool",
    "ToolError",
    "core_tools",
    "cpp_tools",
    "agent_tool",
    "default_toolkit",
    "SUBAGENT_TYPES",
]
