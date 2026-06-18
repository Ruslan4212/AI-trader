from runtime.opencode_client import call_opencode

def create_pr_summary(task: str, code: str):
    prompt = f"""
Create a GitHub PR description.

Task:
{task}

Code:
{code}

Include:
- summary
- changes
- risks
"""
    return call_opencode("reviewer", prompt)
