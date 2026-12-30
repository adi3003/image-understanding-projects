"""Run the tests of every project, each in its own folder. Fails if any project fails.

    python run_tests.py                 all projects
    python run_tests.py small-objects   one project
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def main() -> int:
    wanted = sys.argv[1:]
    failed = []
    for folder in sorted({file.parent.parent for file in ROOT.glob("*/tests/test_*.py")}):
        if wanted and folder.name not in wanted:
            continue
        print(f"\n=== {folder.name} ===", flush=True)
        if subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=folder).returncode:
            failed.append(folder.name)
    print("\nFAILED: " + ", ".join(failed) if failed else "\nAll projects passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
