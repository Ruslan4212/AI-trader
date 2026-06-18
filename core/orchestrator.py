from core.engine import run_devin_plus
from runtime.loop import run_tool_loop
from agents.pipeline import run_full_pipeline as run_pipeline
from core.router import route


def ask(prompt: str):
    mode = route(prompt)

    if mode == "tools":
        return run_tool_loop(prompt)

    if mode == "pipeline":
        return run_pipeline(prompt)

    if mode == "devin_plus":
        return run_devin_plus(prompt)

    return "Unknown mode"
