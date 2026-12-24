"""Serving guard: app and serving modules must not import gensim, pyspark, or JVM bridges."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVING_FILES = [
    ROOT / "app.py",
    ROOT / "src" / "kyc_search" / "search.py",
    ROOT / "src" / "kyc_search" / "citations.py",
    ROOT / "src" / "kyc_search" / "compliance.py",
    ROOT / "src" / "kyc_search" / "audit.py",
    ROOT / "src" / "kyc_search" / "preprocessing.py",
]
FORBIDDEN = {"gensim", "pyspark", "py4j"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
            if node.module == "kyc_search":
                names.update(f"kyc_search.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("path", SERVING_FILES, ids=[p.name for p in SERVING_FILES])
def test_serving_module_has_no_spark_or_gensim_imports(path):
    assert not (_imports(path) & FORBIDDEN)
    assert "kyc_search.train" not in _imports(path)
    assert "kyc_search.build_index" not in _imports(path)


def test_serving_requirements_stay_lean():
    lines = [
        line.strip().lower()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines == ["numpy>=1.24.0", "pandas>=2.0.0", "streamlit>=1.35.0"]
