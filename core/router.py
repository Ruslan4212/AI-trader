def route(prompt: str):
    p = prompt.lower()

    if "project" in p or "build" in p or "system" in p:
        return "devin_plus"

    if "run" in p or "file" in p:
        return "tools"

    return "pipeline"
