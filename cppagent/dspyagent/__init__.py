"""The dspy.ReAct agent — an alternative to RecursiveCodeAgent with the same run(task) interface.

Needs the optional `rlm` extra (`uv sync --extra rlm`, for dspy; no Deno), so it is
imported from here, not from the top-level cppagent package:
`from cppagent.dspyagent import DSPyCodeAgent`.
"""

from cppagent.dspyagent.agent import DSPyCodeAgent, SolveWithTools

__all__ = ["DSPyCodeAgent", "SolveWithTools"]
