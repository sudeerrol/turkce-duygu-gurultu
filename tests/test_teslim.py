"""Teslim koşulları: CLI, göreli yollar, .gitignore, .env.example, requirements."""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from trsent.cli import build_parser

REPO = Path(__file__).resolve().parents[1]
CODE = [REPO / "main.py", *sorted((REPO / "src").rglob("*.py"))]
# import adı -> requirements.txt'teki paket adı
PIP_NAME = {"sklearn": "scikit-learn", "dotenv": "python-dotenv"}


def _req_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.add(re.split(r"[<>=!~\[ ]", line)[0].lower())
    return names


def test_no_absolute_paths():
    bad = re.compile(r"""["'](/home/|/Users/|/content/|/kaggle/|[A-Za-z]:\\\\)""")
    hits = [f"{p.relative_to(REPO)}:{i}" for p in CODE
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if bad.search(line)]
    assert not hits, f"Mutlak yol: {hits}"


def test_env_files():
    assert ".env" in (REPO / ".gitignore").read_text(encoding="utf-8").split()
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    keys = dict(l.split("=", 1) for l in example.splitlines() if "=" in l and not l.startswith("#"))
    assert "ANTHROPIC_API_KEY" in keys and keys["ANTHROPIC_API_KEY"].strip() == "", ".env.example anahtar içermemeli"
    try:
        tracked = subprocess.run(["git", "ls-files", ".env"], cwd=REPO, capture_output=True, text=True).stdout
    except FileNotFoundError:
        pytest.skip("git yok")
    assert tracked.strip() == "", ".env git'e eklenmiş"


def test_imports_are_in_requirements():
    reqs = _req_names(REPO / "requirements.txt")
    third_party = set()
    for p in CODE:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for m in mods:
                top = m.split(".")[0]
                if top not in sys.stdlib_module_names and top != "trsent":
                    third_party.add(PIP_NAME.get(top, top).lower())
    assert not third_party - reqs, f"requirements.txt'te eksik: {third_party - reqs}"


def test_requirements_match_pyproject():
    py = (REPO / "pyproject.toml").read_text(encoding="utf-8").lower()
    missing = [r for r in _req_names(REPO / "requirements.txt") if f'"{r}' not in py]
    assert not missing, f"pyproject.toml'da eksik: {missing}"


def test_every_command_documented():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    sub = next(a for a in build_parser()._actions if a.dest == "cmd")
    missing = [c for c in sub.choices if f"python main.py {c}" not in readme]
    assert not missing, f"README'de anlatılmayan komut: {missing}"


def test_main_help_runs():
    r = subprocess.run([sys.executable, "main.py", "--help"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0 and "prepare" in r.stdout
