"""Run every test_* function in the tests package.

Usage: ``python -m tests.run_tests`` (from the project root).
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
import traceback
from pathlib import Path

# Allow running as a script as well as with ``python -m tests.run_tests``.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PACKAGE_NAME = Path(__file__).resolve().parent.name


def main() -> int:
    package = importlib.import_module(PACKAGE_NAME)

    passed = 0
    failures: list[str] = []

    modules = sorted(
        pkgutil.iter_modules(package.__path__), key=lambda info: info.name
    )
    for info in modules:
        if not info.name.startswith("test_"):
            continue
        module = importlib.import_module(f"{PACKAGE_NAME}.{info.name}")
        tests = [
            (name, obj)
            for name, obj in inspect.getmembers(module, inspect.isfunction)
            if name.startswith("test_") and obj.__module__ == module.__name__
        ]
        print(f"\n{info.name}:")
        for name, test in sorted(tests):
            try:
                test()
            except Exception:
                failures.append(f"{info.name}.{name}")
                print(f"  FAIL {name}")
                traceback.print_exc()
            else:
                passed += 1
                print(f"  pass {name}")

    print(f"\n{passed} passed, {len(failures)} failed")
    for failure in failures:
        print(f"  FAILED {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
