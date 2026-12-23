"""Settings and object lookups shared by messaging tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prosimos.orchestration.config import ProcessSpec
from prosimos.orchestration.protocol import Message

_SETTINGS = TemporaryDirectory(prefix="messaging_tests_")
_FOLDER = Path(_SETTINGS.name)


def order_settings():
    settings = json.loads(Path("testing_scripts/assets/messaging/orders_with_items.json").read_text())
    settings["objects"] = {"order": {"created_by": "Take_Order", "single": True}}
    settings["messages"]["publish"][0]["attributes"] = ["order", "index"]
    path = _FOLDER / "orders_with_items.json"
    path.write_text(json.dumps(settings))
    return str(path)


def _orders(model):
    settings = json.loads(Path(f"testing_scripts/assets/messaging/{model}.json").read_text())
    settings["objects"] = {"order": {"created_by": "Start", "single": True}}
    settings["messages"]["consume"][0]["condition"][0][0]["case_attribute"] = "order"
    if model == "sales":
        settings["messages"]["publish"][0]["attributes"] = ["order", "city"]
    path = _FOLDER / f"{model}.json"
    path.write_text(json.dumps(settings))
    return str(path)


def sales_settings():
    return _orders("sales")


def collected_orders():
    return _orders("orders_and_items")


def held(engine, case=0, kind="order"):
    return engine._env.sim_setup.bpmn_graph.all_attributes[case][kind]


def joined(report, process, kind):
    return [join.object_id for join in report.object_links[process][0] if join.object_type == kind]


def orders(report):
    return joined(report, "Sales", "order")


def items(report):
    return joined(report, "Warehouse", "item")


def item_cases(report):
    return {join.object_id: join.case for join in report.object_links["Warehouse"][0] if join.object_type == "item"}


def publish_for(sender, when, message_type, engine, case=0, kind="order", **attributes):
    """Read the id at publication time, after the corresponding case has created it."""
    sender.at(when, lambda now: [Message(message_type, {kind + "_id": held(engine, case, kind), **attributes})])


def package_settings():
    settings = json.loads(Path("testing_scripts/assets/messaging/packages.json").read_text())
    settings["objects"] = {"package": {"created_by": "Start_Package", "single": True}}
    for point in settings["messages"]["consume"]:
        point["append"] = {"item_ids": "item"}
    settings["messages"]["publish"][0]["attributes"] = ["package", "index"]
    path = _FOLDER / "packages.json"
    path.write_text(json.dumps(settings))
    return str(path)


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


def quote_settings(tmp_path, model, quantity=1):
    settings = json.loads(Path(f"testing_scripts/assets/quotes/{model}.json").read_text())
    sales = model == "sales_quote"
    kind, creator = ("order", "Place_Order") if sales else ("item", "Start")
    settings["objects"] = {kind: {"created_by": creator, "single": True}}
    messages = settings["messages"]
    for point in messages["publish"] + messages["consume"]:
        point.pop("qualifier", None)
    if sales:
        messages["publish"][0]["quote"].update(request="order", quantity=quantity)
        for point in messages["publish"]:
            point["attributes"] = ["order"]
        for point in messages["consume"]:
            point["condition"][0][0]["case_attribute"] = "order"
    else:
        messages["consume"][0]["copy"] = {"order_id": "order"}
    path = tmp_path / f"{model}.json"
    path.write_text(json.dumps(settings))
    return str(path)


def order_cases(report):
    return [join.case for join in report.object_links["Orders"][0] if join.object_type == "order"]


def warehouse_spec(bpmn, json_path, cases):
    """In the estimate and reservation models an item enters at each scheduled arrival."""
    settings = json.loads(Path(json_path).read_text())
    settings["objects"] = {"item": {"created_by": "Start", "single": True}}
    path = _FOLDER / "warehouse.json"
    path.write_text(json.dumps(settings))
    return ProcessSpec("Warehouse", bpmn, str(path), cases)
