from runtime.opencode_client import call_opencode


def architect(plan: str):
    prompt = f"""
You are a senior software architect.

Based on this plan, create a detailed technical architecture:

{plan}

Include:
- Component structure
- Data flow
- Key interfaces
- Technology choices

Return ONLY the architecture description.
"""
    return call_opencode("architect", prompt)
