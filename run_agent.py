#!/usr/bin/env python3
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.orchestrator import ask


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_agent.py <task>")
        print("\nExamples:")
        print("  python run_agent.py 'build a REST API for user management'")
        print("  python run_agent.py 'run tests'")
        print("  python run_agent.py 'create a trading strategy system'")
        sys.exit(1)

    task = " ".join(sys.argv[1:])
    print(f"\n🤖 Multi-Agent Developer System")
    print(f"{'='*50}")
    print(f"Task: {task}\n")

    result = ask(task)

    print(f"\n{'='*50}")
    print("Result:")
    print(result)


if __name__ == "__main__":
    main()
