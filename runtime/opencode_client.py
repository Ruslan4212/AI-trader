import subprocess


AGENT_MAP = {
    "architect": "plan",
    "developer": "build",
    "reviewer": "build",
}

DEFAULT_MODEL = "opencode-go/qwen3.7-plus"


def call_opencode(role: str, prompt: str, model: str = None):
    agent = AGENT_MAP.get(role, "build")
    model_id = model or DEFAULT_MODEL

    cmd = [
        "opencode", "run",
        "--agent", agent,
        "--model", model_id,
        "--dangerously-skip-permissions",
        prompt
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300
    )

    output = result.stdout.strip()

    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip() or output}"

    return output
