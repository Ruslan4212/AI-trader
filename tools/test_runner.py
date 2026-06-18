import subprocess
import shutil


def run_tests(path: str = "."):
    pytest_cmd = shutil.which("pytest")

    if not pytest_cmd:
        return {
            "stdout": "",
            "stderr": "pytest not installed. Run: pip install pytest",
            "code": 1
        }

    result = subprocess.run(
        [pytest_cmd, "-q", path],
        capture_output=True,
        text=True
    )

    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "code": result.returncode
    }
