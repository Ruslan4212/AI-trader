import json
from runtime.opencode_client import call_opencode

SYSTEM_PROMPT = """
You are a tool-using agent.

Return ONLY valid JSON:

{
  "action": "bash|read|write|list|final",
  "input": "",
  "path": "",
  "content": ""
}

If task is complete → action = final
"""

def tool_agent(prompt: str):
    raw = call_opencode("developer", SYSTEM_PROMPT + "\n\n" + prompt)
    return json.loads(raw)
