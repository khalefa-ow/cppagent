"""The dspy.RLM agent — an alternative to RecursiveCodeAgent with the same run(task) interface.

Needs the optional `rlm` extra (`uv sync --extra rlm`), so it is imported from here, not
from the top-level cppagent package: `from cppagent.rlm import RLMCodeAgent`.
"""

from cppagent.rlm.agent import RLMCodeAgent, SolveCodeTask
from cppagent.rlm.base import DSPyAgentBase
from cppagent.rlm.engine import LMEngine

__all__ = ["RLMCodeAgent", "SolveCodeTask", "DSPyAgentBase", "LMEngine"]
