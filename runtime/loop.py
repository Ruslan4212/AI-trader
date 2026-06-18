import json
from agents.tool_agent import tool_agent
from tools.filesystem import read_file, write_file, list_dir
from tools.shell import run_bash
from tools.test_runner import run_tests


def run_tool_loop(prompt: str):
    history = []
    max_iterations = 10

    for i in range(max_iterations):
        try:
            action = tool_agent(prompt + "\n\nHistory:\n" + str(history[-3:]))

            if action.get("action") == "final":
                return action.get("input", "Task completed")

            result = execute_action(action)
            history.append({"action": action, "result": result})

        except Exception as e:
            history.append({"error": str(e)})

    return "Max iterations reached. Last state:\n" + str(history[-3:])


def execute_action(action: dict):
    action_type = action.get("action")

    if action_type == "bash":
        return run_bash(action.get("input", ""))

    elif action_type == "read":
        return read_file(action.get("path", ""))

    elif action_type == "write":
        return write_file(action.get("path", ""), action.get("content", ""))

    elif action_type == "list":
        return list_dir(action.get("path", "."))

    elif action_type == "test":
        return run_tests()

    else:
        return f"Unknown action: {action_type}"
