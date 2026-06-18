from agents.planner import create_plan
from agents.architect import architect
from agents.developer import developer
from agents.debugger import debug
from agents.pr_manager import create_pr_summary

from sandbox.docker_runner import run_in_docker

from tools.git import (
    git_create_branch,
    git_add_all,
    git_commit
)

from tools.test_runner import run_tests
from memory.project_memory import update_project


def run_devin_plus(task: str):
    history = []

    print(f"\n[1/6] Creating branch...")
    try:
        branch = git_create_branch(task)
        print(f"  Branch: {branch}")
    except Exception as e:
        branch = "main"
        print(f"  Using existing branch: {branch}")

    print(f"\n[2/6] Creating plan...")
    plan = create_plan(task)
    print(f"  Plan: {plan[:100]}...")

    print(f"\n[3/6] Designing architecture...")
    arch = architect(plan)
    print(f"  Architecture: {arch[:100]}...")

    print(f"\n[4/6] Generating code...")
    code = developer(f"{arch}\n\nTASK:\n{task}")
    print(f"  Code length: {len(code)} chars")

    for i in range(6):
        print(f"\n[5/6] Iteration {i+1}/6 - Testing...")

        execution = run_in_docker(code)

        test_result = run_tests()

        if execution["code"] == 0 and test_result["code"] == 0:
            print(f"\n[6/6] Success! Committing...")

            git_add_all()
            git_commit(f"success: {task}")

            pr = create_pr_summary(task, code)

            update_project(task, {
                "plan": plan,
                "arch": arch,
                "code": code,
                "branch": branch
            })

            return {
                "status": "SUCCESS",
                "branch": branch,
                "pr": pr,
                "code": code
            }

        error = execution["stderr"] + test_result["stderr"]
        print(f"  Error: {error[:100]}...")
        print(f"  Debugging...")

        code = debug(code, error)

        history.append(error)

    git_commit(f"failed: {task}")

    return {
        "status": "FAILED",
        "history": history
    }
