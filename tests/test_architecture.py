"""Dependency rules of SPEC §5.2, checked statically and in clean processes."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "enredado"


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                prefix = ".".join(base)
                name = f"{prefix}.{node.module}" if node.module else prefix
            else:
                name = node.module or ""
            found.add(name)
            found.update(f"{name}.{alias.name}" for alias in node.names)
    return found


MODULES = {_module_name(p): p for p in SRC.rglob("*.py")}

# (module prefix, forbidden import prefixes)
RULES: list[tuple[str, tuple[str, ...]]] = [
    ("enredado.information", ("pandas", "networkx", "enredado._", "enredado.multiplex")),
    ("enredado._similarity", ("networkx", "enredado._graphs", "enredado._community")),
    ("enredado._community", ("enredado._similarity", "enredado._api", "enredado.multiplex")),
    # _graphs may use only the distance → similarity conversion ([DECISIÓN] SPEC §5.2).
    (
        "enredado._graphs",
        (
            "enredado._similarity.api",
            "enredado._similarity.gower",
            "enredado._similarity.weighting",
            "enredado._similarity.kernels",
            "enredado._similarity.types",
            "enredado._api",
            "enredado._community",
        ),
    ),
    ("enredado._graphs.utils", ("enredado._similarity",)),
    ("enredado.multiplex", ("enredado._similarity", "enredado._api")),
    ("enredado.sklearn", ("sklearn",)),
    ("enredado.viz", ("enredado._similarity", "enredado._api", "enredado._community")),
    ("enredado.datasets", ("enredado._", "enredado.multiplex", "enredado.information")),
]


def _matches(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix if prefix.endswith("_") else prefix + ".")


# D12: the prototype .puml is replaced by the rules of SPEC §5.2, checked here.
@pytest.mark.parametrize(("prefix", "forbidden"), RULES)
def test_dependency_rules(prefix: str, forbidden: tuple[str, ...]) -> None:
    for module, path in MODULES.items():
        if not _matches(module, prefix):
            continue
        for name in _imports(path):
            bad = [f for f in forbidden if _matches(name, f)]
            assert not bad, f"{module} imports {name} (forbidden by SPEC §5.2)"


def test_nothing_imports_datasets() -> None:
    for module, path in MODULES.items():
        if module.startswith("enredado.datasets"):
            continue
        imported = _imports(path)
        assert not any(
            _matches(n, "enredado.datasets") for n in imported if module != "enredado"
        ), f"{module} imports enredado.datasets"


def test_no_print_in_library() -> None:
    for module, path in MODULES.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
        ]
        assert not calls, f"{module} calls print(); use the 'enredado' logger"


def _loaded_after(statement: str) -> set[str]:
    code = f"import sys\n{statement}\nprint(' '.join(sorted(sys.modules)))"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    return set(out.split())


def test_import_does_not_load_heavy_optional_modules() -> None:
    loaded = _loaded_after("import enredado")
    assert "matplotlib" not in loaded
    assert "sklearn" not in loaded


def _transitive_imports(root: str) -> dict[str, set[str]]:
    """Imports of ``root`` and of every enredado module it reaches.

    Importing a subpackage runs ``enredado/__init__``, which loads the whole
    library, so "does not load X in a clean process" (SPEC §12.4) is checked on
    the import graph instead ([DECISIÓN] SPEC §12.4).
    """
    seen: dict[str, set[str]] = {}
    stack = [root]
    while stack:
        module = stack.pop()
        if module in seen or module not in MODULES:
            continue
        seen[module] = _imports(MODULES[module])
        stack.extend(n for n in seen[module] if n in MODULES)
    return seen


@pytest.mark.parametrize(
    ("root", "forbidden"),
    [
        ("enredado.information", ("pandas", "networkx")),
        ("enredado.multiplex", ("enredado._similarity",)),
    ],
)
def test_transitive_rules(root: str, forbidden: tuple[str, ...]) -> None:
    if root not in MODULES:
        pytest.skip(f"{root} not implemented yet")
    for module, names in _transitive_imports(root).items():
        for name in names:
            bad = [f for f in forbidden if _matches(name, f)]
            assert not bad, f"{root} reaches {name} through {module}"


def test_graph_is_a_function() -> None:
    import enredado

    if not hasattr(enredado, "graph"):
        pytest.skip("enredado.graph not implemented yet")
    assert callable(enredado.graph)
    assert not isinstance(enredado.graph, type(enredado))
