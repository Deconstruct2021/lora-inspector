"""Repo promises: licence, docs, offline stdlib, and the test workflow."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from lora_inspector import __version__
from lora_inspector.header import AIRLOCK_URL

ROOT = Path(__file__).resolve().parents[1]

BANNED = {
    "aiohttp",
    "http",
    "httpx",
    "numpy",
    "pickle",
    "requests",
    "safetensors",
    "socket",
    "subprocess",
    "torch",
    "urllib",
}


def test_runtime_imports_stay_in_the_stdlib():
    allowed = set(sys.stdlib_module_names) | {"lora_inspector"}
    for path in (ROOT / "src" / "lora_inspector").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "import pickle" not in source
        assert "pickle.load" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                root = module.split(".", 1)[0]
                assert root not in BANNED, f"{path.name} imports {module}"
                assert root in allowed, f"{path.name} imports {module}"


def test_license_readme_contributing_and_workflow():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Deconstruct" in license_text
    assert "Permission is hereby granted" in license_text

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "not load" in readme.lower() or "does not load" in readme.lower()
    assert "--json" in readme
    assert "--markdown" in readme
    assert "--redact" in readme
    assert "strip" in readme
    assert "card" in readme
    assert "stated in metadata" in readme
    assert "inferred" in readme
    assert "guess" in readme
    assert AIRLOCK_URL in readme
    assert "64 MiB" in readme
    assert "does not use the network" in readme
    assert "3.10" in readme
    assert "at most 40 modules" in readme

    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "pytest" in contributing
    assert "synthetic" in contributing.lower()
    assert "pickle" in contributing.lower()

    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "contents: read" in workflow
    assert "contents: write" not in workflow
    assert "ubuntu-latest" in workflow
    assert "windows-latest" in workflow
    assert "macos-latest" in workflow
    assert "3.10" in workflow
    assert "3.12" in workflow

    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in project
    assert 'requires-python = ">=3.10"' in project
    assert "pytest" in project
