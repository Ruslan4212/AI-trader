import sys
from core.orchestrator import ask

if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:])
    print(ask(prompt))
