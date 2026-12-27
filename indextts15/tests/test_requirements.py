"""deploy/install.sh installs what the service imports (no GPU needed)."""

import ast
import re
import sys
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def imports(path: Path) -> set[str]:
    """Names of the modules from other packages, also of those that a function imports only when it needs them"""
    names = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module)
    return {n.partition(".")[0] for n in names} - sys.stdlib_module_names


def versions(name: str) -> dict[str, str]:
    lines = (ROOT / name).read_text("utf-8").splitlines()
    return {m[1].lower(): m[2] for line in lines if (m := re.match(r"([\w.-]+)(?:\[.*\])?==(\S+)", line))}


def test_every_import_is_named_in_the_requirements():
    named, packages = versions("requirements.txt"), packages_distributions()
    needed = {(module, path.name) for path in (ROOT / "itts").glob("*.py") for module in imports(path)}
    assert len(needed) > 10
    assert not {n for n in needed if not any(d.lower() in named for d in packages.get(n[0], []))}


def test_requirements_and_constraints_agree():
    named, fixed = versions("requirements.txt"), versions("constraints.txt")
    assert named and named == {name: fixed.get(name) for name in named}
