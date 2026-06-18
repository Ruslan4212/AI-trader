from runtime.opencode_client import call_opencode

def generate_tests(code: str):
    prompt = f"""
Generate unit tests for this code.

Return ONLY executable Python tests.

CODE:
{code}
"""
    return call_opencode("developer", prompt)
