"""
The orchestrator is an app of its own: prosimos/orchestrator/ imports nothing from the rest of Prosimos (no
simulation engine, messaging, catalogue, or configuration reader), so it could move to a repository of its own and
talk to any engine through protocol.py.
"""
import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import prosimos.orchestrator

PACKAGE = "prosimos.orchestrator"
FOLDER = Path(prosimos.orchestrator.__file__).parent


def _outside(name):
    return (name == "prosimos" or name.startswith("prosimos.")) and not (
        name == PACKAGE or name.startswith(f"{PACKAGE}."))


def _reaches_outside(node, module):
    """Whether the import statement node, in module, imports a module of Prosimos outside the package."""
    if isinstance(node, ast.Import):
        return any(_outside(alias.name) for alias in node.names)
    if node.level:
        # a relative import counts from the module's package, one package up per further dot
        parts = module.split(".")[:-node.level] + ([node.module] if node.module else [])
    else:
        parts = node.module.split(".")
    source = ".".join(parts)
    if PACKAGE.startswith(f"{source}."):
        # from a package above this one, each name may be a module of its own
        return any(_outside(f"{source}.{alias.name}") for alias in node.names)
    return _outside(source)


def _imports_outside(folder):
    """(file, line) of each import, anywhere in the package's files, of a module of Prosimos outside the package."""
    found = []
    for path in sorted(folder.rglob("*.py")):
        # a package's own file, __init__.py, counts its relative imports from the package itself
        module = ".".join([PACKAGE, *path.relative_to(folder).with_suffix("").parts])
        found.extend((path.name, node.lineno) for node in ast.walk(ast.parse(path.read_text()))
                     if isinstance(node, (ast.Import, ast.ImportFrom)) and _reaches_outside(node, module))
    return found


def test_the_orchestrator_package_imports_nothing_outside_itself():
    assert _imports_outside(FOLDER) == []


@pytest.mark.parametrize("line", [
    "import prosimos.simulation_engine",
    "from prosimos.messaging.model import ConsumePoint",
    "from prosimos.orchestration.config import SimulationConfig",
    "from prosimos.orchestration import catalogue",
    "from prosimos import simulation_setup",
    "from .. import simulation_setup",
    "from ..orchestration.config import ProcessSpec",
    "def later():\n    from prosimos.orchestration.catalogue.picks import Pick",
])
def test_the_check_sees_every_way_of_importing_from_outside(tmp_path, line):
    (tmp_path / "run_loop.py").write_text(f"from prosimos.orchestrator.protocol import Message\n{line}\n")
    assert len(_imports_outside(tmp_path)) == 1


@pytest.mark.parametrize("line", [
    "from prosimos.orchestrator.protocol import Message",
    "from prosimos.orchestrator import protocol",
    "from . import protocol",
    "from .quotes import QuoteBook",
    "import random\nimport numpy",
])
def test_the_check_lets_imports_inside_the_package_and_libraries_through(tmp_path, line):
    (tmp_path / "run_loop.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path) == []


def test_the_orchestrator_runs_scripted_engines_with_nothing_else_of_prosimos_loaded():
    # a fresh interpreter, so modules other tests loaded don't count
    script = textwrap.dedent("""
        import sys
        from datetime import datetime, timezone

        from prosimos.orchestrator.protocol import Message, Verdict
        from prosimos.orchestrator.run_loop import orchestrate
        from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

        shop, warehouse = ScriptedEngine("Shop"), ScriptedEngine("Warehouse")
        shop.publish_at(datetime(2024, 1, 1, 9, tzinfo=timezone.utc), "OrderPlaced", order="o1")
        warehouse.consume("OrderPlaced", lambda message, now: Verdict.CLAIMED)
        report = orchestrate({"Shop": shop, "Warehouse": warehouse}, seed=1)
        print(len(report.claims))
        print(sorted(name for name in sys.modules if name.startswith("prosimos")))
    """)
    root = FOLDER.parent.parent
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    claims, loaded = result.stdout.splitlines()
    assert claims == "1"
    assert [name for name in ast.literal_eval(loaded) if _outside(name) and name != "prosimos"] == []
