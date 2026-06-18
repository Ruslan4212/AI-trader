from runtime.opencode_client import call_opencode

def create_plan(task: str):
    prompt = f"""
You are a senior software planner.

Break this task into steps:

{task}

Return structured plan.
"""
    return call_opencode("architect", prompt)
