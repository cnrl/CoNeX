"""Run every generated CoNeX code snippet and report PASS/FAIL.

Each plate's "CoNeX code" box is written to site/tests/snippets/<id>.py by
site/tests/plates.test.mjs. This script runs each one in a subprocess (60 s
limit) with the interpreter that runs the script itself, and prints PASS/FAIL
per file with the last error line. Exits 1 if any snippet fails.

Run from the repository root, with CoNeX importable (pip install -e . or
PYTHONPATH=.):
    python scripts/site/check_snippets.py
Use --python PATH to run the snippets with a different interpreter.
"""

import argparse
import os
import subprocess
import sys

TIMEOUT = 60

HERE = os.path.dirname(os.path.abspath(__file__))
SNIPPETS = os.path.normpath(os.path.join(HERE, "..", "..", "site", "tests", "snippets"))


def last_error_line(output):
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else "(no output)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter used to run the snippets (default: the one running this script)")
    args = parser.parse_args()

    if not os.path.isdir(SNIPPETS):
        print(f"snippets dir not found: {SNIPPETS}")
        return 1

    files = sorted(f for f in os.listdir(SNIPPETS) if f.endswith(".py"))
    if not files:
        print(f"no snippets found in {SNIPPETS}")
        return 1

    failures = 0
    for name in files:
        path = os.path.join(SNIPPETS, name)
        try:
            proc = subprocess.run(
                [args.python, path],
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
            )
            if proc.returncode == 0:
                print(f"PASS  {name}")
            else:
                failures += 1
                err = last_error_line(proc.stderr or proc.stdout)
                print(f"FAIL  {name}: {err}")
        except subprocess.TimeoutExpired:
            failures += 1
            print(f"FAIL  {name}: timed out after {TIMEOUT}s")

    print(f"\n{len(files) - failures}/{len(files)} snippets passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
