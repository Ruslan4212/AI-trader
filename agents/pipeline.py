from runtime.opencode_client import call_opencode
from agents.planner import create_plan
from agents.test_generator import generate_tests
from tools.test_runner import run_tests
from tools.git import git_add_all, git_commit


def run_full_pipeline(task: str):
    # 1. PLAN
    plan = create_plan(task)

    # 2. CODE
    code = call_opencode("developer", f"Plan:\n{plan}\n\nTask:\n{task}")

    # 3. TESTS
    tests = generate_tests(code)

    # write tests to file
    from tools.filesystem import write_file
    write_file("test_generated.py", tests)

    # 4. RUN TESTS
    result = run_tests()

    # 5. SELF-HEAL LOOP
    if result["code"] != 0:
        code = call_opencode(
            "developer",
            f"""
Fix code based on test failure:

ERROR:
{result['stderr']}

CODE:
{code}
"""
        )

        write_file("main.py", code)
        result = run_tests()

    # 6. GIT COMMIT
    git_add_all()
    git_commit(f"auto: {task}")

    return {
        "plan": plan,
        "code": code,
        "tests": tests,
        "test_result": result
    }
