# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Print docstrings of public classes in installed muons packages."""

import importlib
import inspect
import sys
from importlib.metadata import entry_points


def _load_packages() -> dict[str, object]:
    """Return mapping of package name to module for all muons packages."""
    packages = {}
    for ep in entry_points(group="muons"):
        try:
            packages[ep.name] = importlib.import_module(ep.value)
        except ImportError as e:
            print(f"Warning: Could not load package '{ep.name}': {e}", file=sys.stderr)
    return packages


def _print_class_docstrings(package_name: str, module) -> bool:
    """Print docstrings for all public classes defined in a package."""
    printed = False
    for name in dir(module):
        if name.startswith("_"):
            continue
        obj = getattr(module, name)
        if not inspect.isclass(obj):
            continue
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        doc = inspect.getdoc(obj)
        if doc:
            if not printed:
                print(f"\n{package_name}:")
                printed = True
            print(f"  {name}")
            for line in doc.splitlines():
                print(f"    {line}")
    return printed


def main():
    """Entry point for muons CLI."""
    packages = _load_packages()
    if not packages:
        print("No muons packages found.", file=sys.stderr)
        sys.exit(1)

    found_any = False
    for name, module in sorted(packages.items()):
        if _print_class_docstrings(name, module):
            found_any = True

    if not found_any:
        print("No documented classes found in any package.", file=sys.stderr)


if __name__ == "__main__":
    main()