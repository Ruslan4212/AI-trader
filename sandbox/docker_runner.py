import subprocess
import uuid
import os
import tempfile


def run_in_docker(code: str):
    if not code or code.startswith("ERROR:"):
        return {
            "stdout": "",
            "stderr": f"Invalid code received: {code[:100] if code else 'empty'}",
            "code": 1
        }

    container_name = f"agent_{uuid.uuid4().hex[:8]}"
    work_dir = tempfile.mkdtemp()
    code_path = os.path.join(work_dir, "code.py")

    with open(code_path, "w") as f:
        f.write(code)

    cmd = (
        f"docker run --rm --name {container_name} "
        f"-v {code_path}:/app/code.py "
        f"python:3.11 python /app/code.py"
    )

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60
        )

        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "code": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {
            "stdout": "",
            "stderr": "Execution timeout (60s)",
            "code": 1
        }
    except Exception as e:
        return {
            "stdout": "",
            "stderr": str(e),
            "code": 1
        }
    finally:
        if os.path.exists(code_path):
            os.remove(code_path)
        if os.path.exists(work_dir):
            os.rmdir(work_dir)
