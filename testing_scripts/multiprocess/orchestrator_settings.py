"""
Models moved from single-process Prosimos to the orchestrator in tests: Prosimos's JSON settings may carry keys
Prosimos ignores, while the orchestrator rejects keys it doesn't know. And configurations built in Python, whose
processes all go in one organization.
"""
import json
import tempfile
from pathlib import Path

from prosimos.orchestration.config import Organization
from prosimos.orchestration.prosimos_engine import PROCESS_SETTINGS_KEYS

_FOLDER = Path(tempfile.mkdtemp(prefix="orchestrator_settings_"))


def orchestrator_settings(json_path, name=None):
    """The path of a copy of a single-process model's JSON settings without the keys Prosimos ignores."""
    with open(json_path) as file:
        settings = json.load(file)
    path = _FOLDER / (name or Path(json_path).name)
    path.write_text(json.dumps({key: value for key, value in settings.items() if key in PROCESS_SETTINGS_KEYS}))
    return str(path)


def with_qualifiers(json_path, name=None):
    """The path of a copy of a process's JSON settings whose message entries without a qualifier get their message
    type as one, so that both ends of every message write their OCEL links."""
    with open(json_path) as file:
        settings = json.load(file)
    for entry in settings.get("messages", {}).get("publish", []) + settings.get("messages", {}).get("consume", []):
        entry.setdefault("qualifier", entry["type"])
    path = _FOLDER / (name or f"qualified_{Path(json_path).name}")
    path.write_text(json.dumps(settings))
    return str(path)


def one_organization(processes, catalogues=None):
    """The organizations of a configuration built in Python: one, holding all its processes and the catalogues."""
    return [Organization("Organization", list(processes), dict(catalogues or {}))]


def messaging_settings(model):
    """Object settings for the small messaging models shared across test folders."""
    settings = json.loads((Path("testing_scripts/assets/messaging") / f"{model}.json").read_text())
    messages = settings["messages"]
    single = {"single": True}
    if model in ("sales", "orders_with_verdicts"):
        activity = "Take_Order" if model == "sales" else "Place_Order"
        settings["objects"] = {"order": dict(single, created_by=activity)}
        for point in messages["publish"]:
            point["attributes"][0] = "order"
        for point in messages["consume"]:
            point["condition"][0][0].update(attribute="order", case_attribute="order")
    elif model == "items_awaiting_verdict":
        settings["objects"] = {"item": dict(single, created_by="Start_Item"), "order": single}
        messages["publish"][0]["attributes"] = ["order"]
        start, *branches = messages["consume"]
        start["objects"] = ["order"]
        start["copy"] = {"index": "index"}
        for point in branches:
            point["condition"][0][0].update(attribute="order", case_attribute="order")
    elif model == "bursts":
        settings["objects"] = {"burst": dict(single, created_by="Throw_First")}
        for point in messages["publish"]:
            point["attributes"][0] = "burst"
    elif model == "orders_and_trucks":
        settings["objects"] = {"order": dict(single, created_by="Pack"), "truck": single}
        [catch] = messages["consume"]
        del catch["copy"]
        catch["objects"] = ["truck"]
    else:
        raise ValueError(model)
    path = _FOLDER / f"{model}_objects.json"
    path.write_text(json.dumps(settings))
    return str(path)
