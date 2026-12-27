"""
Each package of the multi-process extension (prosimos/multiprocess/) keeps to its role, so the orchestrator and the
OCEL format could move to repositories of their own and each organization's side could run apart: orchestrator/
imports nothing from the rest of Prosimos (no simulation engine, messaging, catalogue, or configuration reader) and
talks to any engine through protocol.py; ocel/ writes the records it is given and knows of the orchestrator only
protocol.py; organization/ and messaging/ reach the orchestrator only through protocol.py and never import the
runner (runner/); messaging never imports organization; and the rest of Prosimos, the simulator itself, imports none
of the orchestrator, the OCEL format, the organization's side, or the runner. Only the runner imports from every
package, and even it imports nothing of the organizations' catalogues (organization/catalogue/): it never reads one.
"""
import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import prosimos

ROOT = Path(prosimos.__file__).parent.parent
EXTENSION = "prosimos.multiprocess"
ORCHESTRATOR, OCEL, ORGANIZATION = f"{EXTENSION}.orchestrator", f"{EXTENSION}.ocel", f"{EXTENSION}.organization"
MESSAGING, RUNNER, PROTOCOL = f"{EXTENSION}.messaging", f"{EXTENSION}.runner", f"{EXTENSION}.orchestrator.protocol"
CORE = "prosimos"  # everything outside the packages above
CATALOGUE = f"{ORGANIZATION}.catalogue"
# package -> (the modules of Prosimos outside it that it may import, those it may not even so); any package may
# import protocol.py
RULES = {
    ORCHESTRATOR: ((), ()),
    OCEL: ((), ()),
    ORGANIZATION: (("prosimos",), (ORCHESTRATOR, RUNNER)),
    MESSAGING: (("prosimos",), (ORCHESTRATOR, RUNNER, ORGANIZATION)),
    CORE: (("prosimos",), (ORCHESTRATOR, OCEL, ORGANIZATION, RUNNER)),
    RUNNER: (("prosimos",), (CATALOGUE,)),
}


def _folder(package):
    return ROOT.joinpath(*package.split("."))


def _within(name, module):
    return name == module or name.startswith(f"{module}.")


def _outside(name, package):
    """Whether name is a module of Prosimos that the package may not import."""
    # importing a module loads the packages above it, which hold nothing but a docstring
    above = {".".join(each.split(".")[:end]) for each in (package, PROTOCOL) for end in range(1, each.count(".") + 1)}
    if not _within(name, "prosimos") or name in above or _within(name, PROTOCOL):
        return False
    may, may_not = RULES[package]
    if any(_within(name, each) for each in may_not):
        return True
    return not (_within(name, package) or any(_within(name, each) for each in may))


def _reaches_outside(node, module, package):
    """Whether the import statement node, in module of package, imports a module of Prosimos it may not."""
    if isinstance(node, ast.Import):
        return any(_outside(alias.name, package) for alias in node.names)
    if node.level:
        # a relative import counts from the module's package, one package up per further dot
        parts = module.split(".")[:-node.level] + ([node.module] if node.module else [])
    else:
        parts = node.module.split(".")
    source = ".".join(parts)
    if source == "prosimos" or any(each.startswith(f"{source}.") for each in (package, PROTOCOL)):
        # from a package above, each name may be a module of its own
        return any(_outside(f"{source}.{alias.name}", package) for alias in node.names)
    return _outside(source, package)


def _imports_outside(folder, package, skip=()):
    """(file, line) of each import, anywhere in the package's files in folder but those in skip, of a module of
    Prosimos it may not import."""
    found = []
    for path in sorted(folder.rglob("*.py")):
        if any(path.is_relative_to(each) for each in skip):
            continue
        # a package's own file, __init__.py, counts its relative imports from the package itself
        module = ".".join([package, *path.relative_to(folder).with_suffix("").parts])
        found.extend((path.name, node.lineno) for node in ast.walk(ast.parse(path.read_text()))
                     if isinstance(node, (ast.Import, ast.ImportFrom)) and _reaches_outside(node, module, package))
    return found


def _loaded_by(script):
    """The output lines of script, run in a fresh interpreter so that modules other tests loaded don't count, then
    the modules of Prosimos it loaded."""
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(script) + "\nimport sys\n"
                             "print(sorted(name for name in sys.modules if name.startswith('prosimos')))"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    *lines, loaded = result.stdout.splitlines()
    return lines, ast.literal_eval(loaded)


def test_the_orchestrator_package_imports_nothing_outside_itself():
    assert _imports_outside(_folder(ORCHESTRATOR), ORCHESTRATOR) == []


def test_the_ocel_package_imports_only_itself_and_the_protocol():
    assert _imports_outside(_folder(OCEL), OCEL) == []


def test_the_organization_package_reaches_the_orchestrator_only_through_the_protocol_and_never_the_runner():
    assert _imports_outside(_folder(ORGANIZATION), ORGANIZATION) == []


def test_the_messaging_package_never_imports_the_organization_the_runner_or_the_orchestrator_but_its_protocol():
    assert _imports_outside(_folder(MESSAGING), MESSAGING) == []


def test_the_runner_imports_nothing_of_the_organizations_catalogues():
    assert _imports_outside(_folder(RUNNER), RUNNER) == []


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.organization.catalogue.model import CatalogueObject",
    "from prosimos.multiprocess.organization.catalogue import picks",
    "from ..organization.catalogue.timetable import Timetable",
])
def test_the_check_sees_the_runner_import_an_organizations_catalogue(tmp_path, line):
    (tmp_path / "run.py").write_text(f"from prosimos.multiprocess.organization.setup import set_up\n{line}\n")
    assert len(_imports_outside(tmp_path, RUNNER)) == 1


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.organization.setup import set_up",
    "from prosimos.multiprocess.orchestrator.run_loop import orchestrate",
    "from prosimos.multiprocess.ocel.writer import write_ocel",
    "from .config import SimulationConfig",
])
def test_the_check_lets_the_runner_import_every_package_but_the_catalogues(tmp_path, line):
    (tmp_path / "run.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path, RUNNER) == []


def test_the_rest_of_prosimos_imports_none_of_the_orchestrator_the_ocel_format_the_organization_or_the_runner():
    packages = [_folder(package) for package in (ORCHESTRATOR, OCEL, ORGANIZATION, MESSAGING, RUNNER)]
    assert _imports_outside(_folder(CORE), CORE, skip=packages) == []


@pytest.mark.parametrize("line", [
    "import prosimos.simulation_engine",
    "from prosimos.multiprocess.messaging.model import ConsumePoint",
    "from prosimos.multiprocess.runner.config import SimulationConfig",
    "from prosimos.multiprocess.organization import catalogue",
    "from prosimos import simulation_setup",
    "from ... import simulation_setup",
    "from ..organization.settings import ProcessSpec",
    "def later():\n    from prosimos.multiprocess.organization.catalogue.picks import Pick",
])
def test_the_check_sees_every_way_of_importing_from_outside_the_orchestrator(tmp_path, line):
    (tmp_path / "run_loop.py").write_text(f"from prosimos.multiprocess.orchestrator.protocol import Message\n{line}\n")
    assert len(_imports_outside(tmp_path, ORCHESTRATOR)) == 1


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.orchestrator.protocol import Message",
    "from prosimos.multiprocess.orchestrator import protocol",
    "from . import protocol",
    "from .quotes import QuoteBook",
    "import random\nimport numpy",
])
def test_the_check_lets_imports_inside_the_orchestrator_and_libraries_through(tmp_path, line):
    (tmp_path / "run_loop.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path, ORCHESTRATOR) == []


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.orchestrator.run_loop import RunReport",
    "from prosimos.multiprocess.orchestrator import run_loop",
    "from ..orchestrator.quotes import QuoteBook",
    "from prosimos.multiprocess.runner.config import SimulationConfig",
    "from prosimos.multiprocess.organization.catalogue.model import CatalogueObject",
    "from prosimos.multiprocess import runner",
])
def test_the_check_sees_the_ocel_package_import_more_than_the_protocol(tmp_path, line):
    (tmp_path / "writer.py").write_text(f"from prosimos.multiprocess.orchestrator.protocol import JoinedObject\n"
                                        f"{line}\n")
    assert len(_imports_outside(tmp_path, OCEL)) == 1


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.orchestrator.protocol import JoinedObject",
    "from prosimos.multiprocess.orchestrator import protocol",
    "from ..orchestrator.protocol import JoinedObject",
    "from .writer import write_ocel",
    "import json\nimport pytz",
])
def test_the_check_lets_the_ocel_package_import_the_protocol(tmp_path, line):
    (tmp_path / "writer.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path, OCEL) == []


@pytest.mark.parametrize("package, line", [
    (ORGANIZATION, "from prosimos.multiprocess.orchestrator.run_loop import orchestrate"),
    (ORGANIZATION, "from prosimos.multiprocess.orchestrator import quotes"),
    (ORGANIZATION, "from ..orchestrator.load_balancing import offer_order"),
    (ORGANIZATION, "from prosimos.multiprocess.runner.config import SimulationConfig"),
    (ORGANIZATION, "from prosimos.multiprocess.runner.output import MergedLog"),
    (ORGANIZATION, "from prosimos.multiprocess import runner"),
    (MESSAGING, "from prosimos.multiprocess.organization.catalogue.picks import Pick"),
    (MESSAGING, "from prosimos.multiprocess.organization import settings"),
    (MESSAGING, "from ..organization.prosimos_engine import ProsimosEngine"),
    (MESSAGING, "from prosimos.multiprocess.runner.config import SimulationConfig"),
    (MESSAGING, "from prosimos.multiprocess.orchestrator.quotes import QuoteBook"),
])
def test_the_check_sees_the_engine_side_import_the_runner_or_the_orchestrator_beyond_the_protocol(tmp_path, package,
                                                                                                  line):
    (tmp_path / "engine.py").write_text(f"from prosimos.multiprocess.orchestrator.protocol import Message\n{line}\n")
    assert len(_imports_outside(tmp_path, package)) == 1


@pytest.mark.parametrize("package, line", [
    (ORGANIZATION, "from prosimos.multiprocess.orchestrator.protocol import Message"),
    (ORGANIZATION, "from ..orchestrator import protocol"),
    (ORGANIZATION, "from prosimos.multiprocess.messaging.model import ConsumePoint"),
    (ORGANIZATION, "from prosimos.simulation_engine import SimBPMEnv"),
    (ORGANIZATION, "from prosimos.multiprocess.ocel.writer import write_ocel"),
    (ORGANIZATION, "from .catalogue.picks import Pick"),
    (MESSAGING, "from prosimos.multiprocess.orchestrator.protocol import Message"),
    (MESSAGING, "from prosimos.simulation_setup import SimDiffSetup"),
    (MESSAGING, "from .model import ConsumePoint"),
])
def test_the_check_lets_the_engine_side_import_prosimos_and_the_protocol(tmp_path, package, line):
    (tmp_path / "engine.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path, package) == []


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.runner.run import run_engines",
    "from .multiprocess.runner import report",
    "from prosimos.multiprocess.organization.setup import set_up",
    "from prosimos.multiprocess.ocel.writer import write_ocel",
    "from prosimos.multiprocess.orchestrator.run_loop import orchestrate",
    "from prosimos.multiprocess import organization",
    "from prosimos.multiprocess import runner",
])
def test_the_check_sees_the_simulator_import_what_only_the_runner_may(tmp_path, line):
    (tmp_path / "simulation_engine.py").write_text(f"from prosimos.multiprocess.messaging.model import ConsumePoint\n"
                                                   f"{line}\n")
    assert len(_imports_outside(tmp_path, CORE)) == 1


@pytest.mark.parametrize("line", [
    "from prosimos.multiprocess.messaging.model import ConsumePoint",
    "from prosimos.simulation_setup import SimDiffSetup",
    "from .simulation_setup import SimDiffSetup",
    "from prosimos.multiprocess import messaging",
    "from prosimos.multiprocess.orchestrator.protocol import Message",
])
def test_the_check_lets_the_simulator_import_itself_messaging_and_the_protocol(tmp_path, line):
    (tmp_path / "simulation_engine.py").write_text(f"{line}\n")
    assert _imports_outside(tmp_path, CORE) == []


def test_the_orchestrator_runs_scripted_engines_with_nothing_else_of_prosimos_loaded():
    lines, loaded = _loaded_by("""
        from datetime import datetime, timezone

        from prosimos.multiprocess.orchestrator.protocol import Message, Verdict
        from prosimos.multiprocess.orchestrator.run_loop import orchestrate
        from testing_scripts.multiprocess.scripted_engine import ScriptedEngine

        shop, warehouse = ScriptedEngine("Shop"), ScriptedEngine("Warehouse")
        shop.publish_at(datetime(2024, 1, 1, 9, tzinfo=timezone.utc), "OrderPlaced", order="o1")
        warehouse.consume("OrderPlaced", lambda message, now: Verdict.CLAIMED)
        report = orchestrate({"Shop": shop, "Warehouse": warehouse}, seed=1)
        print(len(report.claims))
    """)
    assert lines == ["1"]
    assert [name for name in loaded if _outside(name, ORCHESTRATOR)] == []


def test_an_ocel_file_is_written_from_records_with_nothing_else_of_prosimos_loaded(tmp_path):
    path = tmp_path / "ocel.json"
    lines, loaded = _loaded_by(f"""
        import json
        from datetime import datetime, timezone

        from prosimos.multiprocess.ocel.writer import OcelProcess, write_ocel
        from prosimos.multiprocess.orchestrator.protocol import JoinedObject

        at = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
        join = JoinedObject(0, "order", "Shop-order-4f5d0ddc", "Take_Order", at, 0)
        rows = [("Shop", {{"case_id": "0", "activity": "Take order", "resource": "Clerk", "start_time": at,
                           "enable_time": at, "end_time": at}})]
        write_ocel({str(path)!r}, {{"Shop": OcelProcess(joins=(join,), row_orders=(0,), row_start_orders=(0,))}}, rows,
                   created_objects=[("order", "Shop-order-4f5d0ddc", [])])
        with open({str(path)!r}) as f:
            ocel = json.load(f)
        print([relationship["objectId"] for event in ocel["events"] for relationship in event["relationships"]])
    """)
    assert lines == ["['Shop-order-4f5d0ddc', 'Shop-order-4f5d0ddc']"]
    assert [name for name in loaded if _outside(name, OCEL)] == []


def test_an_organization_sets_up_its_engines_with_nothing_of_the_runner_or_the_orchestrator_loaded():
    lines, loaded = _loaded_by("""
        from datetime import datetime, timezone

        from prosimos.multiprocess.organization.settings import Organization, ProcessSpec
        from prosimos.multiprocess.organization.setup import set_up

        assets = "testing_scripts/assets/order_routing"
        sales = ProcessSpec("Sales", f"{assets}/sales.bpmn", f"{assets}/sales.json", 5)
        setup = set_up(Organization("Shop", [sales]), datetime(2024, 1, 1, 9, tzinfo=timezone.utc), 1)
        print(sorted(setup))
    """)
    assert lines == ["['Sales']"]
    assert [name for name in loaded if _outside(name, ORGANIZATION)] == []
