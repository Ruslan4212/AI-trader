from runtime.opencode_client import call_opencode


def debug(code: str, error: str):
    prompt = f"""
You are a senior debugger.

Fix this code to resolve the error completely.

CODE:
{code}

ERROR:
{error}

Return ONLY the fixed code. No explanations.
"""
    return call_opencode("developer", prompt)
