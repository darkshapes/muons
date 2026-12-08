# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Behavioural tests for the muons CLI."""

import subprocess
import sys


def test_muons_cli_runs():
    """muons command executes and produces output."""
    result = subprocess.run([sys.executable, "-m", "muons"], capture_output=True, text=True)
    assert result.returncode == 0
    assert len(result.stdout) > 0


def test_muons_cli_shows_packages():
    """muons command lists installed packages."""
    result = subprocess.run([sys.executable, "-m", "muons"], capture_output=True, text=True)
    assert result.returncode == 0
    # Should contain package names (at least one of the known ones)
    output = result.stdout.lower()
    assert any(name in output for name in ["gfxdevice", "imagefile", "rngstate", "noisevariant"])


def test_muons_cli_shows_class_docstrings():
    """muons command shows class names and their docstrings."""
    result = subprocess.run([sys.executable, "-m", "muons"], capture_output=True, text=True)
    assert result.returncode == 0
    lines = result.stdout.splitlines()
    # Find class names (2-space indent, not package headers)
    class_lines = [line.strip() for line in lines if line.startswith("  ") and not line.startswith("    ") and not line.endswith(":")]
    assert len(class_lines) > 0, "No classes found in output"
    # Verify each class has at least one docstring line (4-space indent) somewhere after it
    for class_name in class_lines:
        idx = next(i for i, line in enumerate(lines) if line.strip() == class_name and line.startswith("  "))
        has_docstring = False
        for line in lines[idx + 1 :]:
            if line.startswith("    "):
                has_docstring = True
                break
            if line.startswith("  ") and not line.startswith("    "):
                break  # hit next class or package header
        assert has_docstring, f"Class {class_name} has no docstring"


def test_muons_cli_no_private_classes():
    """muons command does not show private classes (starting with _)."""
    result = subprocess.run([sys.executable, "-m", "muons"], capture_output=True, text=True)
    assert result.returncode == 0
    lines = result.stdout.splitlines()
    class_lines = [line.strip() for line in lines if line.startswith("  ") and not line.startswith("    ") and not line.endswith(":")]
    for class_name in class_lines:
        assert not class_name.startswith("_"), f"Private class {class_name} should not be shown"