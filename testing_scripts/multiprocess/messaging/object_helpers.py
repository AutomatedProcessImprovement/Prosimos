"""Settings and object lookups shared by messaging tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prosimos.multiprocess.orchestrator.protocol import Message
from prosimos.multiprocess.organization.settings import ProcessSpec

_SETTINGS = TemporaryDirectory(prefix="messaging_tests_")
_FOLDER = Path(_SETTINGS.name)


def held(engine, case=0, kind="order"):
    return engine._env.sim_setup.bpmn_graph.all_attributes[case][kind]


def joined(report, process, kind):
    return [join.object_id for join in report.object_links[process][0] if join.object_type == kind]


def orders(report):
    return joined(report, "Sales", "order")


def items(report):
    return joined(report, "Warehouse", "item")


def item_cases(report):
    return {join.object_id: join.case_id for join in report.object_links["Warehouse"][0] if join.object_type == "item"}


def publish_for(sender, when, message_type, engine, case=0, kind="order", **attributes):
    """Read the id at publication time, after the corresponding case has created it."""
    sender.at(when, lambda now: [Message(message_type, {kind + "_id": held(engine, case, kind), **attributes})])


def management_settings(tmp_path):
    """Order Management with absolute paths so the temporary configuration can live elsewhere."""
    folder = Path("testing_scripts/assets/order_management").resolve()
    data = json.loads((folder / "simulation.json").read_text())
    for spec in data["organizations"][0]["processes"]:
        for key in ("bpmn_path", "json_path"):
            spec[key] = str(folder / spec[key])
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(data))
    return path


def order_cases(report):
    return [join.case_id for join in report.object_links["Orders"][0] if join.object_type == "order"]


def warehouse_spec(bpmn, json_path, cases):
    """In the estimate and reservation models an item enters at each scheduled arrival."""
    settings = json.loads(Path(json_path).read_text())
    settings["objects"] = {"item": {"created_by": "Start", "single": True}}
    path = _FOLDER / "warehouse.json"
    path.write_text(json.dumps(settings))
    return ProcessSpec("Warehouse", bpmn, str(path), cases)
