import subprocess

def git_checkout(branch: str):
    subprocess.run(["git", "checkout", "-B", branch])

def git_add_all():
    subprocess.run(["git", "add", "."])

def git_commit(msg: str):
    subprocess.run(["git", "commit", "-m", msg])

def git_create_branch(task_id: str):
    branch = f"agent/{task_id.replace(' ', '_')}"
    git_checkout(branch)
    return branch
