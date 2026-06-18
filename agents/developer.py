from runtime.opencode_client import call_opencode


def developer(task: str):
    prompt = f"""
You are a senior software developer.

Implement the following task with clean, production-ready code:

{task}

Return ONLY executable Python code. No explanations.
"""
    return call_opencode("developer", prompt)
