from runtime.opencode_client import call_opencode

def validate_result(task: str, code: str, test_output: str):
    prompt = f"""
You are a strict senior reviewer.

Task:
{task}

Code:
{code}

Test output:
{test_output}

Return ONLY: PASS or FAIL + reason.
"""
    return call_opencode("reviewer", prompt)
