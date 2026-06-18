import subprocess

def run_in_sandbox(cmd: str):
    return subprocess.run(
        ["bash", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=20
    ).stdout
