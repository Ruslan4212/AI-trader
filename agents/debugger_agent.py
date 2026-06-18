from runtime.opencode_client import call_opencode

def debug(code: str, error: str):
    prompt = f"""
Fix this code with full correctness.

CODE:
{code}

ERROR:
{error}

Return ONLY fixed code.
"""
    return call_opencode("developer", prompt)
