"""The coding agent: reads, lists and edits files in its workspace
(HARNESS_CODING_DIR), each edit after the owner approves it."""
from harness.agents.coding.prompt import SYSTEM_PROMPT
from harness.agents.coding.tools import build_tools
from harness.agents.definition import AgentDefinition

AGENT = AgentDefinition(name="coding", prompt=SYSTEM_PROMPT, tools=build_tools)
